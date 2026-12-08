"""Package the ViSA repository + Kaggle adapter into pushable Kaggle notebooks."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[1]
TOP_EXCLUDE_DIRS = {'logs', 'datasets', 'artifacts', 'out', 'docs', 'assets', '.idea'}
ANYWHERE_EXCLUDE_DIRS = {'.git', '__pycache__', '.venv'}
EXCLUDE_SUFFIXES = {'.pyc', '.pyo', '.pth', '.ipynb', '.so', '.dylib', '.dll'}


def make_source_tarball() -> tuple[bytes, str, str]:
    try:
        commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        commit = 'unknown'

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        for path in sorted(REPO_ROOT.rglob('*')):
            rel = path.relative_to(REPO_ROOT)
            if rel.parts[0] in TOP_EXCLUDE_DIRS:
                continue
            if any(part in ANYWHERE_EXCLUDE_DIRS for part in rel.parts):
                continue
            if rel.parts[:2] == ('kaggle', 'out'):
                continue
            if path.is_file() and path.suffix in EXCLUDE_SUFFIXES:
                continue
            if path.is_file() and rel.parts[:3] == ('fastreid', 'evaluation', 'rank_cylib') and path.suffix == '.c':
                continue
            if path.is_dir():
                continue
            info = tar.gettarinfo(str(path), arcname=str(rel))
            info.uid = 0
            info.gid = 0
            info.uname = 'root'
            info.gname = 'root'
            with path.open('rb') as f:
                tar.addfile(info, f)
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    return raw, sha, commit


import pprint


def make_notebook(settings: dict, source_b64: str, source_sha: str, commit: str, title: str, preflight: bool) -> dict:
    intro = (
        f"# {title}\n\n"
        f"Base commit `{commit}` + local resumable ViSA fixes/adapters embedded (`sha256:{source_sha[:12]}`).\n"
        f"Datasets: `{settings['datasets']}`.\n"
    )
    settings_code = 'SETTINGS = ' + pprint.pformat(settings, indent=4, sort_dicts=False) + '\n'
    runner_code = f"""import base64, hashlib, io, tarfile
from pathlib import Path

SOURCE_B64 = {source_b64!r}
source_bytes = base64.b64decode(SOURCE_B64)
assert hashlib.sha256(source_bytes).hexdigest() == {source_sha!r}
Path('/tmp/visa-source.tar.gz').write_bytes(source_bytes)
repo = Path('/tmp/visa-source')
repo.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(source_bytes)) as bundle:
    try:
        bundle.extractall(repo, filter='data')
    except TypeError:
        bundle.extractall(repo)
namespace = {{'__name__': 'visa_kaggle_runtime'}}
exec(compile((repo / 'kaggle/runtime.py').read_text(), 'kaggle/runtime.py', 'exec'), namespace)
SETTINGS['source_commit'] = {commit!r}
namespace['main'](SETTINGS)
"""
    outro = (
        "## Outputs\n"
        "`/kaggle/working/visa-artifacts/<dataset>/` contains `epochs.jsonl`, `progress.json`, "
        "`best-evaluation.json`, `summary.json`, `training.png`, `console.log`, `model_best.pth`, `model_last.pth`, "
        "and `model_final.pth` upon reaching `max_epoch`. Archived to `"
        + settings['artifact_dataset']
        + "`."
    )

    def cell(kind: str, text: str) -> dict:
        lines = text.splitlines(keepends=True)
        if kind == 'code':
            return {
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {'trusted': True},
                'outputs': [],
                'source': lines,
            }
        return {
            'cell_type': 'markdown',
            'metadata': {},
            'source': lines,
        }

    return {
        'cells': [
            cell('markdown', intro),
            cell('code', settings_code),
            cell('markdown', '## Extract embedded source and run ViSA runtime'),
            cell('code', runner_code),
            cell('markdown', outro),
        ],
        'metadata': {
            'kernelspec': {
                'display_name': 'Python 3',
                'language': 'python',
                'name': 'python3',
            },
            'language_info': {
                'name': 'python',
                'version': '3.10.0',
            },
        },
        'nbformat': 4,
        'nbformat_minor': 4,
    }


def write_kernel_bundle(out_dir: Path, slug: str, title: str, nb: dict, gpu: bool, dataset_sources: list[str]):
    out_dir.mkdir(parents=True, exist_ok=True)
    nb_name = f'{slug.split("/")[-1]}.ipynb'
    (out_dir / nb_name).write_text(json.dumps(nb, indent=1))
    meta = {
        'id': slug,
        'title': title,
        'code_file': nb_name,
        'language': 'python',
        'kernel_type': 'notebook',
        'is_private': True,
        'enable_gpu': gpu,
        'enable_tpu': False,
        'enable_internet': True,
        'keywords': ['gpu'] if gpu else [],
        'dataset_sources': dataset_sources,
        'kernel_sources': [],
        'competition_sources': [],
        'model_sources': [],
    }
    if gpu:
        meta['machine_shape'] = 'NvidiaTeslaT4'
    (out_dir / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--user', default='rizwanabdullah05')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--max-epoch', type=int, default=120)
    parser.add_argument('--eval-period', type=int, default=10)
    parser.add_argument('--session-hours', type=float, default=8.5)
    parser.add_argument('--archive-minutes', type=int, default=25)
    parser.add_argument('--artifact-dataset', default=None)
    parser.add_argument('--monitor-dataset', default=None)
    parser.add_argument('--train-slug', default=None)
    parser.add_argument('--train-title', default='ViSA Reproduction T4x2')
    parser.add_argument('--train-out-subdir', default='train')
    parser.add_argument('--peer-kernel', default=None)
    parser.add_argument('--attach-artifacts-dataset', action='store_true')
    args = parser.parse_args()

    raw, sha, commit = make_source_tarball()
    b64 = base64.b64encode(raw).decode('ascii')
    print(f'Source tarball: {len(raw)} bytes, sha256={sha}, commit={commit}')

    out_base = REPO_ROOT / 'kaggle' / 'out'
    artifact_handle = args.artifact_dataset or f'{args.user}/visa-reproduction-artifacts'
    monitor_handle = args.monitor_dataset or f'{args.user}/visa-training-heartbeat'

    preflight_settings = {
        'datasets': ['CARGO', 'AG_ReID_v2', 'LAGPeR'],
        'artifact_dataset': artifact_handle,
        'monitor_dataset': monitor_handle,
        'batch_size': args.batch_size,
        'max_epoch': args.max_epoch,
        'eval_period': args.eval_period,
        'preflight_only': True,
        'test_upload': True,
    }
    train_settings = {
        'datasets': ['CARGO', 'AG_ReID_v2', 'LAGPeR'],
        'artifact_dataset': artifact_handle,
        'monitor_dataset': monitor_handle,
        'batch_size': args.batch_size,
        'test_batch_size': 128,
        'max_epoch': args.max_epoch,
        'eval_period': args.eval_period,
        'session_hours': args.session_hours,
        'archive_minutes': args.archive_minutes,
        'heartbeat_seconds': 600,
        'quota_reserve_seconds': 900,
        'preflight_only': False,
    }
    if args.peer_kernel:
        train_settings['peer_kernel'] = args.peer_kernel

    base_datasets = [
        f'{args.user}/person-reid-cargo-g2a-lagper',
        'thienbao1604/ag-reid-v2',
    ]
    train_datasets = list(base_datasets)
    if args.attach_artifacts_dataset:
        train_datasets.append(artifact_handle)

    nb_pre = make_notebook(preflight_settings, b64, sha, commit, 'ViSA Runtime Preflight', preflight=True)
    write_kernel_bundle(
        out_base / 'preflight',
        f'{args.user}/visa-runtime-preflight',
        'ViSA Runtime Preflight',
        nb_pre,
        gpu=False,
        dataset_sources=base_datasets,
    )

    train_slug = args.train_slug or f'{args.user}/visa-reproduction-t4x2'
    nb_train = make_notebook(train_settings, b64, sha, commit, args.train_title, preflight=False)
    write_kernel_bundle(
        out_base / args.train_out_subdir,
        train_slug,
        args.train_title,
        nb_train,
        gpu=True,
        dataset_sources=train_datasets,
    )
    print(f'Wrote notebooks to {out_base}')


if __name__ == '__main__':
    main()
