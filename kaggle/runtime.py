"""Runs inside Kaggle's notebook Python; heavy data and environments stay on Kaggle."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.request

WORK = Path('/kaggle/working')
ART = WORK / 'visa-artifacts'
REPO = Path('/tmp/visa-source')
ENV = Path('/tmp/visa-env')
DATA = Path('/tmp/visa-datasets')
STARTED = time.time()

DATASET_NAMES = ('CARGO', 'AG_ReID_v2', 'LAGPeR')


def run(cmd, **kwargs):
    print('+', ' '.join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kwargs)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def _normalize_txt(src: Path, dst: Path):
    lines = src.read_text(errors='replace').splitlines()
    normalized = '\n'.join(line.strip().replace('\\', '/') for line in lines if line.strip())
    dst.write_text((normalized + '\n') if normalized else '')


def _validate_split_files(target_root: Path, base_rel: str, split_files: list):
    entries = {}
    base = target_root / base_rel if base_rel else target_root

    def mounted_file_exists(relative: str) -> bool:
        path = base / relative
        if path.parent not in entries:
            try:
                entries[path.parent] = set(os.listdir(path.parent))
            except FileNotFoundError:
                entries[path.parent] = set()
        return path.name in entries[path.parent]

    counts = {}
    for split in split_files:
        split_path = target_root / split
        if not split_path.exists():
            raise RuntimeError(f'Missing split file: {split_path}')
        lines = [line for line in split_path.read_text().splitlines() if line.strip()]
        print('VISA_VALIDATE_SPLIT', target_root.name, split, len(lines), flush=True)
        missing = [s for s in lines if not mounted_file_exists(s)]
        if missing:
            raise RuntimeError(f'{target_root.name}/{split}: {len(missing)} referenced files missing; first={missing[:3]}')
        counts[split] = len(lines)
    return counts


def _count_jpgs_two_level(root_dir: Path) -> int:
    total = 0
    with os.scandir(root_dir) as it:
        for entry in it:
            if entry.is_dir():
                with os.scandir(entry.path) as sub:
                    total += sum(1 for f in sub if f.name.endswith('.jpg'))
            elif entry.name.endswith('.jpg'):
                total += 1
    return total


def _has_any_jpg(root_dir: Path) -> bool:
    if not root_dir.exists():
        return False
    with os.scandir(root_dir) as it:
        for entry in it:
            if entry.is_dir():
                with os.scandir(entry.path) as sub:
                    if any(f.name.endswith('.jpg') for f in sub):
                        return True
            elif entry.name.endswith('.jpg'):
                return True
    return False


def prepare_data(validate_files: bool = True):
    log_stage(f'Discovering dataset roots under /kaggle/input (validate_files={validate_files})')
    DATA.mkdir(exist_ok=True)
    report = {}
    roots = {'LAGPeR': [], 'CARGO': [], 'AG_ReID_v2_img': []}
    agreidv2_meta_files = {}

    image_dirs = {
        'bounding_box_train', 'bounding_box_test_aerial', 'bounding_box_test_ground',
        'query_aerial', 'query_ground', 'bounding_box_gallery',
        'train', 'query', 'gallery', 'train_all',
        'bbox_train', 'bbox_test',
    }

    for current, dirs, files in os.walk('/kaggle/input'):
        cpath = Path(current)
        for fname in files:
            if fname in {
                'qut_attribute_v8.mat',
                'exp1_aerial_to_cctv.txt',
                'exp2_aerial_to_wearable.txt',
                'exp4_cctv_to_aerial.txt',
                'exp5_wearable_to_aerial.txt',
            } and fname not in agreidv2_meta_files:
                agreidv2_meta_files[fname] = cpath / fname

        found = None
        if 'bounding_box_train' in dirs and 'exp5_G2A+G.txt' in files:
            found = 'LAGPeR'
        elif {'train', 'query', 'gallery'} <= set(dirs):
            found = 'CARGO'
        elif {'train_all', 'query', 'gallery'} <= set(dirs):
            found = 'AG_ReID_v2_img'

        if found:
            log_stage(f'Found dataset root {found}: {current}')
            roots[found].append(cpath)
            dirs[:] = []
        else:
            dirs[:] = [d for d in dirs if d not in image_dirs]

    for name in ['LAGPeR', 'CARGO']:
        matches = roots[name]
        if len(matches) != 1:
            raise RuntimeError(f'{name}: expected one dataset root, found {matches}. Check input dataset attachments.')
        source = matches[0]
        target = DATA / name
        if not target.exists():
            target.mkdir(parents=True)
            for item in source.iterdir():
                if item.suffix == '.txt':
                    _normalize_txt(item, target / item.name)
                else:
                    (target / item.name).symlink_to(item)
        train_path = target / ('bounding_box_train' if name == 'LAGPeR' else 'train')
        if validate_files:
            log_stage(f'Counting train images for {name}')
            train_count = _count_jpgs_two_level(train_path)
            if not train_count:
                raise RuntimeError(f'No training images at {train_path}')
            report[name] = dict(source=str(source), train_images=train_count)
            if name == 'LAGPeR':
                log_stage('Validating LAGPeR split files')
                report[name]['splits'] = _validate_split_files(
                    target, '', ['exp3_A2G+.txt', 'exp4_G2A+.txt', 'exp5_G2A+G.txt']
                )
        else:
            if not _has_any_jpg(train_path):
                raise RuntimeError(f'No training images at {train_path}')
            if name == 'LAGPeR':
                for split in ['exp3_A2G+.txt', 'exp4_G2A+.txt', 'exp5_G2A+G.txt']:
                    if not (target / split).exists():
                        raise RuntimeError(f'Missing split file: {target / split}')
            report[name] = dict(source=str(source), fast_prepared=True)

    ag_matches = roots['AG_ReID_v2_img']
    if len(ag_matches) != 1:
        raise RuntimeError(f'AG_ReID_v2: expected one image root (train_all/query/gallery), found {ag_matches}.')
    ag_img_source = ag_matches[0]
    ag_target = DATA / 'AG-ReID.v2'
    if not ag_target.exists():
        ag_target.mkdir(parents=True)
        (ag_target / 'AG-ReID.v2').symlink_to(ag_img_source)
        parent_meta = ag_img_source.parent
        for fname in [
            'qut_attribute_v8.mat',
            'exp1_aerial_to_cctv.txt',
            'exp2_aerial_to_wearable.txt',
            'exp4_cctv_to_aerial.txt',
            'exp5_wearable_to_aerial.txt',
        ]:
            cand = parent_meta / fname if (parent_meta / fname).exists() else agreidv2_meta_files.get(fname)
            if cand is None or not cand.exists():
                raise RuntimeError(f'AG_ReID_v2: required file {fname} not found under /kaggle/input')
            if cand.suffix == '.txt':
                _normalize_txt(cand, ag_target / fname)
            else:
                (ag_target / fname).symlink_to(cand)

    if validate_files:
        log_stage('Counting train images for AG_ReID_v2')
        ag_train_count = _count_jpgs_two_level(ag_target / 'AG-ReID.v2' / 'train_all')
        if not ag_train_count:
            raise RuntimeError(f'No training images at {ag_target / "AG-ReID.v2" / "train_all"}')
        log_stage('Validating AG_ReID_v2 split files')
        report['AG_ReID_v2'] = dict(
            source=str(ag_img_source),
            train_images=ag_train_count,
            splits=_validate_split_files(
                ag_target,
                'AG-ReID.v2',
                [
                    'exp1_aerial_to_cctv.txt',
                    'exp2_aerial_to_wearable.txt',
                    'exp4_cctv_to_aerial.txt',
                    'exp5_wearable_to_aerial.txt',
                ],
            ),
        )
    else:
        if not _has_any_jpg(ag_target / 'AG-ReID.v2' / 'train_all'):
            raise RuntimeError(f'No training images at {ag_target / "AG-ReID.v2" / "train_all"}')
        report['AG_ReID_v2'] = dict(source=str(ag_img_source), fast_prepared=True)

    write_json(ART / 'dataset-validation.json', report)
    log_stage('Dataset setup complete')
    print(json.dumps(report, indent=2), flush=True)
    os.environ['FASTREID_DATASETS'] = str(DATA)


def log_stage(msg: str):
    line = f'[{time.time() - STARTED:7.1f}s] {msg}'
    print(line, flush=True)
    log_path = ART / 'runtime-stage.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('a') as f:
        f.write(line + '\n')


def bootstrap_tools():
    log_stage('Bootstrapping uv and kagglehub')
    run([sys.executable, '-m', 'pip', 'install', '--quiet', 'uv==0.13.1', 'kagglehub==1.0.3'])


def install_environment(require_dual_gpu=True):
    log_stage(f'Installing environment (require_dual_gpu={require_dual_gpu})')
    uv = shutil.which('uv') or str(Path(sys.executable).parent / 'uv')
    os.environ['UV_CACHE_DIR'] = '/tmp/visa-uv-cache'
    if not (ENV / 'bin/python').exists():
        run([uv, 'venv', '--python', '3.10', ENV])
    py = ENV / 'bin/python'
    if require_dual_gpu:
        run([
            uv, 'pip', 'install', '--python', py,
            'torch==2.2.2', 'torchvision==0.17.2',
            '--index-url', 'https://download.pytorch.org/whl/cu121',
        ])
    else:
        run([
            uv, 'pip', 'install', '--python', py,
            'torch==2.2.2', 'torchvision==0.17.2',
            '--index-url', 'https://download.pytorch.org/whl/cpu',
        ])
    run([uv, 'pip', 'install', '--python', py, '-r', REPO / 'kaggle/requirements-training.txt'])
    os.environ['PATH'] = str(ENV / 'bin') + ':' + os.environ['PATH']
    os.environ['PYTHONUNBUFFERED'] = '1'
    os.environ['OMP_NUM_THREADS'] = '2'
    if require_dual_gpu:
        run([
            py, '-c',
            "import torch; print(torch.__version__); "
            "print([(torch.cuda.get_device_name(i), torch.cuda.get_device_properties(i).total_memory) for i in range(torch.cuda.device_count())]); "
            "assert torch.cuda.device_count() == 2, f'Expected 2 GPUs (T4x2), got {torch.cuda.device_count()}'",
        ])
    with (ART / 'environment-freeze.txt').open('w') as f:
        subprocess.run([uv, 'pip', 'freeze', '--python', str(py)], stdout=f, check=True)
    run([py, 'setup.py', 'build_ext', '--inplace'], cwd=REPO / 'fastreid/evaluation/rank_cylib')
    shutil.rmtree('/tmp/visa-uv-cache', ignore_errors=True)
    log_stage('Environment ready')
    return py


def quarantine_cargo(py):
    """Validate CARGO training images once and exclude only invalid ones.

    Query/gallery are deliberately never filtered so published evaluation splits remain untouched.
    """
    report = ART / 'CARGO-data-integrity.json'
    source = (DATA / 'CARGO' / 'train').resolve().parent
    if report.exists():
        details = json.loads(report.read_text())
        os.environ['VISA_CARGO_BAD_TRAIN_IMAGES'] = os.pathsep.join(
            Path(row['path']).name for row in details['excluded_train_images']
        )
        log_stage(f'Reused CARGO integrity report ({len(details["excluded_train_images"])} bad train images)')
        return
    log_stage('Scanning CARGO training images for corrupt JPEGs')
    code = r'''
import concurrent.futures, json, sys
from PIL import Image
from pathlib import Path
source, report_path, stage_log = map(Path, sys.argv[1:])
images = sorted((source / "train").glob("Cam*/*.jpg"))
def validate(path):
    try:
        with Image.open(path) as image:
            image.verify()
        return None
    except Exception as error:
        return {"path": str(path.relative_to(source)), "error": type(error).__name__}
bad_relative = []
with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
    for index, result in enumerate(pool.map(validate, images), 1):
        if result:
            bad_relative.append(result)
        if index % 5000 == 0 or index == len(images):
            msg = f"VISA_CARGO_SCAN {index}/{len(images)} invalid={len(bad_relative)}"
            print(msg, flush=True)
            with stage_log.open("a") as f:
                f.write(msg + "\n")
report = {
    "source": str(source),
    "validation": "parallel PIL verification of all training images",
    "train_images_checked": len(images),
    "excluded_train_images": bad_relative,
    "query_gallery_modified": False,
}
report_path.write_text(json.dumps(report, indent=2))
print("VISA_CARGO_INTEGRITY", len(images), "invalid", len(bad_relative), flush=True)
'''
    run([py, '-c', code, source, report, ART / 'runtime-stage.log'])
    details = json.loads(report.read_text())
    os.environ['VISA_CARGO_BAD_TRAIN_IMAGES'] = os.pathsep.join(
        Path(row['path']).name for row in details['excluded_train_images']
    )
    log_stage(f'Finished CARGO scan ({len(details["excluded_train_images"])} bad train images)')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def pretrained():
    dest = Path('/tmp/jx_vit_base_p16_224-80ecf9dd.pth')
    url = 'https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/' + dest.name
    if not dest.exists():
        print('VISA_PRETRAIN_DOWNLOAD: fetching ImageNet ViT weights', flush=True)
        partial = dest.with_suffix('.part')
        for attempt in range(3):
            try:
                downloaded = 0
                next_report = 64 * 1024 * 1024
                with urllib.request.urlopen(url, timeout=60) as response, partial.open('wb') as out:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        if downloaded >= next_report:
                            print('VISA_PRETRAIN_BYTES', downloaded, flush=True)
                            next_report += 64 * 1024 * 1024
                partial.replace(dest)
                break
            except Exception:
                partial.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                print('VISA_PRETRAIN_RETRY', attempt + 1, flush=True)
    digest = sha256_file(dest)
    if not digest.startswith('80ecf9dd'):
        raise RuntimeError(f'Pretrained weight SHA256 mismatch: {digest}')
    write_json(ART / 'pretrained.json', dict(url=url, sha256=digest))
    print('VISA_PRETRAIN_READY', digest, flush=True)
    return dest


def snapshot_upload(handle, note):
    import kagglehub
    stale = WORK / '.visa-upload'
    if stale.exists():
        shutil.rmtree(stale, ignore_errors=True)
    stage = Path('/tmp/visa-upload')
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    checkpoint_paths = []
    for p in sorted(ART.rglob('*')):
        if not p.is_file() or p.name.endswith('.tmp') or p.name.startswith('_'):
            continue
        if p.suffix == '.pth':
            checkpoint_paths.append(p)
        else:
            dest = stage / p.relative_to(ART)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
    if checkpoint_paths:
        with tarfile.open(stage / 'checkpoints.tar', 'w') as bundle:
            for path in checkpoint_paths:
                try:
                    bundle.add(path, arcname=str(path.relative_to(ART)))
                except FileNotFoundError:
                    pass
    try:
        kagglehub.dataset_upload(handle, str(stage), version_notes=note)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    print(f'VISA_ARCHIVED {handle}: {note}', flush=True)


def restore(handle):
    if list(ART.glob('*/progress.json')):
        print('Using existing local Kaggle session checkpoints.', flush=True)
        return
    import kagglehub
    print('VISA_RESTORE_ARCHIVE', handle, flush=True)
    try:
        source = Path(kagglehub.dataset_download(handle))
    except Exception as e:
        if '404' not in str(e) and 'not found' not in str(e).lower():
            raise
        print('No previous archive: starting a new experiment.', flush=True)
        return
    try:
        previous_settings = source / 'run-settings.json'
        if previous_settings.exists():
            old = json.loads(previous_settings.read_text())
            new = json.loads((ART / 'run-settings.json').read_text())
            if not old.get('preflight_only'):
                for key in ['batch_size', 'max_epoch', 'eval_period']:
                    if key in old and old.get(key) != new.get(key):
                        raise RuntimeError(
                            f'Resume setting changed: {key} ({old.get(key)} -> {new.get(key)}); '
                            'choose a new archive dataset for a new experiment.'
                        )
        if (source / 'CARGO-data-integrity.json').exists() and not (ART / 'CARGO-data-integrity.json').exists():
            shutil.copy2(source / 'CARGO-data-integrity.json', ART / 'CARGO-data-integrity.json')
        if (source / 'checkpoints').is_dir():
            shutil.copytree(source / 'checkpoints', ART, dirs_exist_ok=True)
        if (source / 'checkpoints.tar').exists():
            with tarfile.open(source / 'checkpoints.tar') as bundle:
                bundle.extractall(ART, filter='data')
        for name in DATASET_NAMES:
            candidates = list(source.glob(f'**/{name}/progress.json'))
            if not candidates:
                continue
            src = candidates[0].parent
            dst = ART / name
            shutil.copytree(src, dst, dirs_exist_ok=True)
            info = json.loads((dst / 'progress.json').read_text())
            epoch_file = dst / f'model_epoch_{info["epoch"]:04d}.pth'
            last = dst / 'model_last.pth'
            if epoch_file.exists() and (not last.exists() or not os.path.samefile(epoch_file, last)):
                last.unlink(missing_ok=True)
                os.link(epoch_file, last)
            best_epoch = info.get('best_epoch')
            if best_epoch is not None:
                best_epoch_file = dst / f'model_epoch_{best_epoch:04d}.pth'
                if best_epoch_file.exists():
                    best = dst / 'model_best.pth'
                    if not best.exists() or not os.path.samefile(best_epoch_file, best):
                        best.unlink(missing_ok=True)
                        os.link(best_epoch_file, best)
            if info.get('complete') and last.exists():
                final = dst / 'model_final.pth'
                final.unlink(missing_ok=True)
                os.link(last, final)
                for pth in dst.glob('model_epoch_*.pth'):
                    if pth != epoch_file:
                        pth.unlink(missing_ok=True)
            (dst / 'last_checkpoint').write_text('model_last.pth')
            print('Restored', name, (dst / 'progress.json').read_text(), flush=True)
    finally:
        if 'kagglehub' in str(source):
            shutil.rmtree(source, ignore_errors=True)


def make_plots():
    code = r'''
import os
os.environ['MPLBACKEND'] = 'Agg'
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root = Path('/kaggle/working/visa-artifacts')
for p in root.glob('*/epochs.jsonl'):
    rows = [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
    if not rows:
        continue
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for k in sorted({k for row in rows for k in row['metrics']}):
        if 'loss' in k or k.endswith('/mAP') or k.endswith('/Rank-1') or k in ('mAP', 'Rank-1'):
            values = [(r['epoch'], r['metrics'][k]) for r in rows if k in r['metrics']]
            ax = axes[0] if 'loss' in k else axes[1]
            ax.plot(*zip(*values), label=k)
    for ax in axes:
        ax.set_xlabel('Epoch')
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=6)
        ax.grid(alpha=.3)
    fig.suptitle(p.parent.name)
    fig.tight_layout()
    fig.savefig(p.parent / 'training.png', dpi=160)
    plt.close(fig)
    progress = json.loads((p.parent / 'progress.json').read_text())
    evaluations = [r for r in rows if r.get('evaluation')]
    summary = {
        'dataset': p.parent.name,
        'progress': progress,
        'last_evaluation': evaluations[-1] if evaluations else None,
    }
    (p.parent / 'summary.json').write_text(json.dumps(summary, indent=2))
'''
    try:
        run([ENV / 'bin/python', '-c', code])
    except subprocess.CalledProcessError as error:
        (ART / 'plot-error.txt').write_text(str(error))
        print('VISA_PLOT_ERROR: checkpoint archive will still be saved', flush=True)


def upload_heartbeat_once(settings, stage='running'):
    import kagglehub
    folder = Path('/tmp/visa-heartbeat')
    folder.mkdir(exist_ok=True)
    for topfile in ['runtime-stage.log', 'dataset-validation.json', 'CARGO-data-integrity.json', 'preflight-ok.json', 'failure.txt']:
        if (ART / topfile).exists():
            shutil.copy2(ART / topfile, folder / topfile)
    for name in settings['datasets']:
        src = ART / name
        dst = folder / name
        dst.mkdir(exist_ok=True)
        for filename in ['progress.json', 'best-evaluation.json', 'launch.json', 'epochs.jsonl', 'summary.json']:
            if (src / filename).exists():
                shutil.copy2(src / filename, dst / filename)
        if (src / 'console.log').exists():
            with (src / 'console.log').open('rb') as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 65536))
                (dst / 'console-tail.log').write_bytes(f.read())
    write_json(
        folder / 'heartbeat.json',
        dict(time=time.time(), stage=stage, elapsed_hours=(time.time() - STARTED) / 3600),
    )
    kagglehub.dataset_upload(settings['monitor_dataset'], str(folder), version_notes=f'Heartbeat: {stage}')
    print('VISA_HEARTBEAT_PUBLISHED', stage, flush=True)


def publish_heartbeat(stop, settings):
    interval = settings.get('heartbeat_seconds', 600)
    while not stop.is_set():
        try:
            upload_heartbeat_once(settings, stage='preflight' if settings.get('preflight_only') else 'training')
        except Exception as e:
            print('VISA_HEARTBEAT_ERROR', str(e)[:400], flush=True)
        stop.wait(interval)


def quota_budget(settings):
    from kagglehub.clients import build_kaggle_client
    with build_kaggle_client() as client:
        quota = client.kernels.kernels_api_client.get_accelerator_quota_statistics()
    remaining = (quota.gpu_quota.total_time_allowed - quota.gpu_quota.time_used).total_seconds()
    reserve = settings.get('quota_reserve_seconds', 900)
    budget = min(settings['session_hours'] * 3600, remaining - reserve)
    write_json(
        ART / 'gpu-quota.json',
        dict(
            allowed_hours=quota.gpu_quota.total_time_allowed.total_seconds() / 3600,
            used_hours=quota.gpu_quota.time_used.total_seconds() / 3600,
            remaining_hours=remaining / 3600,
            training_budget_hours=budget / 3600,
            refresh_time=str(quota.quota_refresh_time),
        ),
    )
    print('GPU quota and budget:', (ART / 'gpu-quota.json').read_text(), flush=True)
    if budget < 900:
        raise RuntimeError(f'Insufficient GPU quota ({remaining/3600:.2f}h remaining with {reserve}s reserve); retry after refresh {quota.quota_refresh_time}.')
    return STARTED + budget


def _dataset_cmd(py, name, weights, output, settings):
    config_map = {
        'CARGO': 'configs/CARGO/visa.yml',
        'AG_ReID_v2': 'configs/AGReIDv2/visa.yml',
        'LAGPeR': 'configs/LAGPeR/visa.yml',
    }
    cmd = [
        str(py), 'kaggle/train_wrapper.py',
        '--config-file', config_map[name],
        '--num-gpus', '2',
        '--resume',
        'MODEL.BACKBONE.PRETRAIN_PATH', str(weights),
        'OUTPUT_DIR', str(output),
        'SOLVER.MAX_EPOCH', str(settings['max_epoch']),
        'DATALOADER.NUM_WORKERS', '2',
        'TEST.IMS_PER_BATCH', str(settings.get('test_batch_size', 128)),
        'TEST.EVAL_PERIOD', str(settings['eval_period']),
    ]
    if settings.get('batch_size'):
        cmd += ['SOLVER.IMS_PER_BATCH', str(settings['batch_size'])]
    if name == 'CARGO':
        # Include reverse ground-to-aerial evaluation alongside standard CARGO protocols
        cmd += ['DATASETS.TESTS', '("CARGO", "CARGO_AG", "CARGO_GA", "CARGO_AA", "CARGO_GG")']
    return cmd


def main(settings):
    ART.mkdir(parents=True, exist_ok=True)
    handle = settings['artifact_dataset']
    write_json(ART / 'run-settings.json', settings)
    src_digest = sha256_file(Path('/tmp/visa-source.tar.gz'))
    write_json(ART / 'source-manifest.json', dict(sha256=src_digest, author_commit=settings.get('source_commit')))
    shutil.copy2('/tmp/visa-source.tar.gz', ART / 'source.tar.gz')

    preflight_only = bool(settings.get('preflight_only', False))
    bootstrap_tools()

    peer_kernel = settings.get('peer_kernel')
    if peer_kernel and not preflight_only:
        try:
            from kagglehub.clients import build_kaggle_client
            from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest
            owner, slug = peer_kernel.split('/', 1)
            req = ApiGetKernelSessionStatusRequest()
            req.user_name = owner
            req.kernel_slug = slug
            with build_kaggle_client() as client:
                peer_res = client.kernels.kernels_api_client.get_kernel_session_status(req)
            peer_status = str(getattr(peer_res, 'status', '')).upper()
            log_stage(f'Peer kernel {peer_kernel} status: {peer_status}')
            if 'RUNNING' in peer_status:
                log_stage(f'Peer kernel {peer_kernel} is already RUNNING; yielding and exiting cleanly.')
                return
        except Exception as e:
            log_stage(f'Peer kernel check skipped ({type(e).__name__}: {str(e)[:200]})')

    heartbeat_stop = threading.Event()
    hb_settings = dict(settings)
    if preflight_only:
        hb_settings['heartbeat_seconds'] = 60
    heartbeat = threading.Thread(target=publish_heartbeat, args=(heartbeat_stop, hb_settings), daemon=True)
    heartbeat.start()

    try:
        prepare_data(validate_files=preflight_only)
        py = install_environment(require_dual_gpu=not preflight_only)
        if not preflight_only:
            restore(handle)
        quarantine_cargo(py)
        log_stage('Running checkpoint unit test')
        run([py, 'kaggle/check_checkpoint.py'], cwd=REPO)

        if preflight_only:
            log_stage('Running CPU dataset + model smoke test')
            smoke_code = r'''
import os
from fastreid.config import get_cfg
from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.modeling.meta_arch import build_model
root = os.environ["FASTREID_DATASETS"]
for name in [
    "CARGO", "CARGO_AG", "CARGO_GA", "CARGO_AA", "CARGO_GG",
    "AG_ReID_v2", "AG_ReID_v2_G2A", "AG_ReID_v2_A2W", "AG_ReID_v2_W2A",
    "LAGPeR", "LAGPeR_A2G", "LAGPeR_G2A", "LAGPeR_G2AG",
]:
    ds = DATASET_REGISTRY.get(name)(root=root)
    print("VISA_DS_OK", name, len(ds.train), len(ds.query), len(ds.gallery), flush=True)
for cfg_file in ["configs/CARGO/visa.yml", "configs/AGReIDv2/visa.yml", "configs/LAGPeR/visa.yml"]:
    cfg = get_cfg()
    cfg.merge_from_file(cfg_file)
    cfg.MODEL.BACKBONE.PRETRAIN = False
    cfg.MODEL.HEADS.NUM_CLASSES = 100
    cfg.MODEL.DEVICE = "cpu"
    m = build_model(cfg)
    print("VISA_MODEL_OK", cfg_file, sum(p.numel() for p in m.parameters()), flush=True)
'''
            run([py, '-c', smoke_code], cwd=REPO)
            write_json(ART / 'preflight-ok.json', dict(time=time.time(), elapsed_seconds=time.time() - STARTED))
            if settings.get('test_upload', False):
                log_stage('Uploading preflight artifacts')
                snapshot_upload(handle, 'CPU Preflight: dataset validation, CARGO integrity and environment check')
            log_stage('VISA_PREFLIGHT_PASSED')
            try:
                upload_heartbeat_once(hb_settings, stage='preflight_passed')
            except Exception:
                pass
            return

        weights = pretrained()
        if not list(ART.glob('*/progress.json')):
            snapshot_upload(handle, 'Preflight: dataset validation, environment and exact source')
        deadline = quota_budget(settings)
        os.environ['VISA_DEADLINE'] = str(deadline)

        archive_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = None
        last_archive = time.time()

        try:
            for name in settings['datasets']:
                progress = ART / name / 'progress.json'
                if progress.exists() and json.loads(progress.read_text()).get('complete'):
                    log_stage(f'{name} already complete — skipping')
                    continue
                if time.time() >= deadline:
                    log_stage(f'Session budget deadline reached before starting {name}')
                    break
                output = ART / name
                output.mkdir(exist_ok=True)
                cmd = _dataset_cmd(py, name, weights, output, settings)
                write_json(
                    output / 'launch.json',
                    dict(
                        command=cmd,
                        seed=0,
                        distributed_note='DDP 2xT4 (total batch 128 = 64/GPU, matching config SOLVER.IMS_PER_BATCH=128).',
                    ),
                )
                log_stage(f'Launching training for {name}')
                with (output / 'console.log').open('a', buffering=1) as log:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=REPO,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                    for line in proc.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        if future is not None and future.done():
                            try:
                                future.result()
                            except Exception as e:
                                print('VISA_ARCHIVE_RETRY_NEEDED', str(e)[:400], flush=True)
                            future = None
                        if time.time() - last_archive >= settings['archive_minutes'] * 60 and future is None:
                            future = archive_pool.submit(snapshot_upload, handle, f'Periodic snapshot: {name}')
                            last_archive = time.time()
                    rc = proc.wait()
                if rc:
                    raise RuntimeError(f'{name} training process exited {rc}; see {output}/console.log')
                if future is not None:
                    future.result()
                    future = None
                if progress.exists() and json.loads(progress.read_text()).get('complete'):
                    info = json.loads(progress.read_text())
                    epoch_file = output / f'model_epoch_{info["epoch"]:04d}.pth'
                    for pth in output.glob('model_epoch_*.pth'):
                        if pth != epoch_file:
                            pth.unlink(missing_ok=True)
                make_plots()
                snapshot_upload(handle, f'{name}: checkpoint and metrics')
                try:
                    upload_heartbeat_once(settings, stage=f'finished_session_{name}')
                except Exception as e:
                    print('VISA_HEARTBEAT_ERROR', str(e)[:400], flush=True)
                if not progress.exists() or not json.loads(progress.read_text()).get('complete'):
                    break
        finally:
            archive_pool.shutdown(wait=True)
            try:
                make_plots()
            finally:
                snapshot_upload(handle, 'Session end: durable resumable artifacts')
        write_json(ART / 'session-end.json', dict(time=time.time(), elapsed_hours=(time.time() - STARTED) / 3600))
        log_stage(f'VISA_SESSION_FINISHED: artifact dataset {handle}')
    except BaseException:
        (ART / 'failure.txt').write_text(traceback.format_exc())
        try:
            upload_heartbeat_once(hb_settings, stage='failed')
        except Exception:
            pass
        raise
    finally:
        heartbeat_stop.set()
        heartbeat.join(timeout=60)
        try:
            upload_heartbeat_once(hb_settings, stage='final')
        except Exception:
            pass
