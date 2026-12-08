"""Run locally (CPU) or in Kaggle (CUDA) before launching long training."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from fastreid.utils.checkpoint import Checkpointer
from kaggle.train_wrapper import EpochCheckpoint, preserve_gradient_buffers
from fastreid.utils.params import ContiguousParams

device = 'cuda' if torch.cuda.is_available() else 'cpu'
out = Path('/tmp/visa-checkpoint-test')
if out.exists():
    shutil.rmtree(out)
out.mkdir()

model = torch.nn.Linear(2, 2).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.9)
scaler = torch.cuda.amp.GradScaler() if device == 'cuda' else None
checkpointables = dict(optimizer=optimizer, lr_sched=scheduler)
if scaler is not None:
    checkpointables['grad_scaler'] = scaler
check = Checkpointer(model, str(out), **checkpointables)
trainer = NS(
    cfg=NS(OUTPUT_DIR=str(out), DATASETS=NS(TESTS=['fixture']), TEST=NS(EVAL_PERIOD=1)),
    checkpointer=check,
    max_epoch=4,
)
trainer.storage = NS(latest=lambda: {'total_loss': (1.0, trainer.iter)})
hook = EpochCheckpoint()
hook.trainer = trainer
hook.before_train()

for epoch, metric in enumerate([50.0, 40.0, 60.0, 55.0]):
    optimizer.zero_grad()
    loss = model(torch.ones(2, 2, device=device)).sum()
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()
    scheduler.step()
    trainer.epoch, trainer.iter = epoch, (epoch + 1) * 10
    trainer._last_eval_results = {'metric': metric}
    hook.before_epoch()
    hook.after_step()
    with contextlib.redirect_stdout(io.StringIO()):
        hook.after_epoch()

last = torch.load(out / 'model_last.pth', map_location='cpu', weights_only=False)
best = torch.load(out / 'model_best.pth', map_location='cpu', weights_only=False)
final = torch.load(out / 'model_final.pth', map_location='cpu', weights_only=False)
assert last['epoch'] == 3 and best['epoch'] == 2 and final['epoch'] == 3
assert last['best_metric'] == 60.0 and last['best_epoch'] == 3
assert len(list(out.glob('model_epoch_*.pth'))) == 2
assert len((out / 'epochs.jsonl').read_text().splitlines()) == 4
assert (out / 'last_checkpoint').read_text() == 'model_last.pth'
assert json.loads((out / 'progress.json').read_text())['complete']
expected_keys = ['model', 'optimizer', 'lr_sched', 'rng_by_rank'] + (['grad_scaler'] if scaler is not None else [])
assert all(k in last for k in expected_keys)

other = torch.nn.Linear(2, 2).to(device)
opt2 = torch.optim.SGD(other.parameters(), lr=0.7, momentum=0.9)
sched2 = torch.optim.lr_scheduler.StepLR(opt2, 1, gamma=0.9)
ckpt2_args = dict(optimizer=opt2, lr_sched=sched2)
scale2 = torch.cuda.amp.GradScaler() if device == 'cuda' else None
if scale2 is not None:
    ckpt2_args['grad_scaler'] = scale2
resumed = Checkpointer(other, str(out), **ckpt2_args)
metadata = resumed.resume_or_load('', resume=True)
assert metadata['epoch'] + 1 == 4
for p, q in zip(model.parameters(), other.parameters()):
    assert torch.equal(p, q)
assert opt2.param_groups[0]['lr'] == optimizer.param_groups[0]['lr']
assert sched2.state_dict() == scheduler.state_dict()
if scale2 is not None:
    assert scale2.state_dict() == scaler.state_dict()

hook2 = EpochCheckpoint()
hook2.trainer = trainer
hook2.before_train()
assert hook2.best == 60.0

flat_model = torch.nn.Linear(2, 2).to(device)
flat_params = ContiguousParams([
    dict(params=[p], lr=0.1, weight_decay=0.0, freeze_status='normal')
    for p in flat_model.parameters()
])
flat_optimizer = torch.optim.SGD(flat_params.contiguous(), lr=0.1, momentum=0.9)
preserve_gradient_buffers(flat_optimizer)
flat_scaler = torch.cuda.amp.GradScaler() if device == 'cuda' else None
before = flat_model.weight.detach().clone()
for _ in range(2):
    flat_optimizer.zero_grad()
    loss = flat_model(torch.ones(2, 2, device=device)).sum()
    if flat_scaler is not None:
        flat_scaler.scale(loss).backward()
        flat_scaler.step(flat_optimizer)
        flat_scaler.update()
    else:
        loss.backward()
        flat_optimizer.step()
    flat_params.assert_buffer_is_valid()
assert not torch.equal(before, flat_model.weight)

print(f'VISA_CHECKPOINT_TEST_PASSED (device={device})')
shutil.rmtree(out)
