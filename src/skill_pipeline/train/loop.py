"""The training loop shared by every policy, readable top to bottom.

Settings come from the JSON config file (skill_pipeline.train.config). The policy type in that file
picks the builder: skill_pipeline.train.act.build or skill_pipeline.train.smolvla.build. Each returns
the same pieces (data loader, policy, processors, optimizer, optional learning-rate scheduler), so the
loop does not care which model it trains.

One training step:

    DataLoader ──► batch (raw)       images [0,1], state, chunk of future actions, pad mask, task text
               ──► preprocessor      to GPU, normalise; SmolVLA also tokenises the task text
               ──► policy.forward    ACT: L1 + kl_weight * KL      SmolVLA: flow-matching MSE
               ──► loss.backward     gradients for every weight that trains
               ──► clip_grad_norm    cap the gradient size (one bad batch can't wreck the model)
               ──► optimizer.step    AdamW nudges the weights
               ──► scheduler.step    SmolVLA only: warm-up, then cosine decay of the learning rate

Checkpoints use lerobot-train's folder layout (skill_pipeline.checkpoints), so
<Policy>.from_pretrained(...) loads them.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from skill_pipeline.checkpoints import save_checkpoint
from skill_pipeline.train.config import RunConfig
from skill_pipeline.utils import unique_dir


def _builder(policy_type: str):
    if policy_type == "act":
        from skill_pipeline.train.act import build
    elif policy_type == "smolvla":
        from skill_pipeline.train.smolvla import build
    else:
        raise ValueError(f"no builder for policy type {policy_type!r}")
    return build


def _loss_parts(policy_type: str, parts: dict) -> dict:
    """The extra loss numbers worth logging. Names match the earlier ACT runs' TensorBoard tags."""
    if policy_type == "act":
        return dict(l1=parts["l1_loss"], kl=parts.get("kld_loss", 0.0))
    return {}


def forever(loader):
    """An endless stream of batches: a fresh pass over the DataLoader each epoch (so it reshuffles).

    Not itertools.cycle: cycle keeps a copy of every batch of the first epoch to replay it later. That
    is ~1.6 MB per sample (two float camera images), so 55k samples (the 8-task generalist) need ~87 GB
    of RAM, and every later epoch would repeat the first epoch's batches in the same order.
    """
    while True:
        yield from loader


def train(cfg: RunConfig) -> Path:
    out, t = unique_dir(cfg.out_dir), cfg.train  # an existing folder is never overwritten
    out.mkdir(parents=True)
    print(f"output folder: {out}", flush=True)
    b = _builder(cfg.policy_type)(cfg)
    policy, preprocessor, optimizer, scheduler = b["policy"], b["preprocessor"], b["optimizer"], b.get("scheduler")

    n_params = sum(p.numel() for p in policy.parameters())
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"{cfg.policy_type}: tasks {cfg.experiment.tasks}, {len(b['episodes'])} demos, {len(b['dataset']):,} samples, "
          f"{n_params / 1e6:.1f}M parameters ({n_train / 1e6:.1f}M trained), {t.steps:,} steps of batch {t.batch_size} "
          f"= {t.steps * t.batch_size / len(b['dataset']):.1f} passes over the data")
    # The exact config used (after overrides) and the exact demos, so any result can be traced back.
    (out / "config_used.json").write_text(json.dumps(cfg.source, indent=2))
    (out / "run.json").write_text(json.dumps(
        dict(episodes=b["episodes"], dataset_revision=b["data"].revision), indent=2))

    writer = SummaryWriter(out / "tensorboard")
    policy.train()
    batches = forever(b["loader"])  # we count steps, not epochs
    t_last = time.perf_counter()

    for step in range(1, t.steps + 1):
        batch = preprocessor(next(batches))
        loss, parts = policy.forward(batch)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=t.grad_clip_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()

        if step % t.log_every == 0 or step == 1:
            dt = time.perf_counter() - t_last
            t_last = time.perf_counter()
            rate = (t.log_every if step > 1 else 1) / dt
            scalars = dict(loss=loss.item(), **_loss_parts(cfg.policy_type, parts), grad_norm=grad_norm.item(),
                           lr=optimizer.param_groups[0]["lr"], steps_per_s=rate)
            for k, v in scalars.items():
                writer.add_scalar(f"train/{k}", v, step)
            eta = (t.steps - step) / rate / 60
            extra = "  ".join(f"{k.upper()} {v:.4f}" for k, v in _loss_parts(cfg.policy_type, parts).items())
            print(f"step {step:6d}  loss {scalars['loss']:.4f}  {extra + '  ' if extra else ''}"
                  f"grad {scalars['grad_norm']:6.2f}  lr {scalars['lr']:.2e}  {rate:5.1f} steps/s  ETA {eta:5.1f} min",
                  flush=True)  # visible at once in a nohup log file

        if step % t.save_every == 0 or step == t.steps:
            path = save_checkpoint(out, step, policy, preprocessor, b["postprocessor"])
            print(f"           saved {path}", flush=True)

    writer.close()
    if torch.cuda.is_available():
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    return out / "checkpoints" / "last" / "pretrained_model"
