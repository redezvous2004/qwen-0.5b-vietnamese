"""Pretraining loop: next-token prediction on packed blocks, AdamW, linear warmup then cosine decay, bf16 autocast.

One optimizer step = batch_size x grad_accum blocks = 8 x 4 x 512 = 16,384 tokens with the defaults.
"""
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader

from .generate import generate
from .model import Model, save_checkpoint


@dataclass
class TrainConfig:
  block_size: int = 512
  batch_size: int = 8
  grad_accum: int = 4
  num_workers: int = 2
  num_epochs: int = 1
  lr: float = 3e-4
  min_lr_ratio: float = 0.1
  weight_decay: float = 0.01
  betas: Tuple[float, float] = (0.9, 0.95)
  warmup_ratio: float = 0.03
  grad_clip: float = 1.0
  log_every: int = 20
  eval_every: int = 500
  sample_every: int = 1000
  save_every: int = 2000
  eval_batches: int = 50
  seed: int = 42
  wandb_project: Optional[str] = None
  sample_prompts: Tuple[str, ...] = ('hôm nay trời', 'việt nam là một', 'trong lĩnh vực khoa học')


def cosine_schedule(optimizer, total_steps, warmup_steps, min_ratio=0.1):
  """Learning rate factor: 0 -> 1 linearly during warmup, then a cosine from 1 down to min_ratio."""
  def factor(step):
    if step < warmup_steps:
      return step / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
  return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def make_optimizer(model, config: TrainConfig):
  """No weight decay on vectors (biases, norm weights)."""
  decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and 'norm' not in n]
  no_decay = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and 'norm' not in n)]
  return torch.optim.AdamW([{'params': decay, 'weight_decay': config.weight_decay}, {'params': no_decay, 'weight_decay': 0.0}],
                           lr=config.lr, betas=config.betas)


def autocast(device):
  if device.type != 'cuda':
    return nullcontext()
  return torch.autocast('cuda', dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)


@torch.no_grad()
def evaluate(model, loader, max_batches=None):
  """Mean next-token loss over the batches, and its perplexity exp(loss)."""
  model.eval()
  device = next(model.parameters()).device
  total = count = 0
  for i, batch in enumerate(loader):
    if max_batches and i >= max_batches:
      break
    batch = batch.to(device, non_blocking=True)
    with autocast(device):
      _, loss = model(batch, labels=batch)
    total, count = total + loss.item(), count + 1
  model.train()
  mean = total / max(1, count)
  return mean, math.exp(min(mean, 20))


def pretrain(model: Model, tokenizer, train_set, val_set, config: TrainConfig, out_dir):
  """Saves out_dir/best (lowest validation loss on eval_batches batches), out_dir/steps/step_N and out_dir/final."""
  out_dir = Path(out_dir)
  device = next(model.parameters()).device
  generator = torch.Generator().manual_seed(config.seed)
  train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True, drop_last=True, generator=generator,
                            num_workers=config.num_workers, pin_memory=device.type == 'cuda')
  val_loader = DataLoader(val_set, batch_size=config.batch_size, drop_last=True, num_workers=config.num_workers)
  total_steps = len(train_loader) // config.grad_accum * config.num_epochs
  optimizer = make_optimizer(model, config)
  scheduler = cosine_schedule(optimizer, total_steps, max(1, int(total_steps * config.warmup_ratio)), config.min_lr_ratio)
  scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and not torch.cuda.is_bf16_supported())

  run = None
  if config.wandb_project:
    import wandb
    run = wandb.init(project=config.wandb_project, config={**asdict(config), **asdict(model.config)})

  model.train()
  optimizer.zero_grad(set_to_none=True)
  step, best, start = 0, float('inf'), time.time()
  window_loss = window_micro = 0
  for epoch in range(config.num_epochs):
    for i, batch in enumerate(train_loader):
      batch = batch.to(device, non_blocking=True)
      with autocast(device):
        _, loss = model(batch, labels=batch)
      if not torch.isfinite(loss):
        raise RuntimeError(f'loss is not finite at step {step}')
      window_loss, window_micro = window_loss + loss.item(), window_micro + 1
      scaler.scale(loss / config.grad_accum).backward()
      if (i + 1) % config.grad_accum:
        continue
      scaler.unscale_(optimizer)
      grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
      scaler.step(optimizer)
      scaler.update()
      scheduler.step()
      optimizer.zero_grad(set_to_none=True)
      step += 1

      if step % config.log_every == 0:
        if run:
          run.log({'step': step, 'train/loss': window_loss / window_micro, 'train/lr': scheduler.get_last_lr()[0],
                   'train/grad_norm': float(grad_norm)})
        window_loss = window_micro = 0
      if step % config.eval_every == 0:
        val_loss, val_ppl = evaluate(model, val_loader, config.eval_batches)
        print(f'[eval] step {step:,} | val_loss {val_loss:.4f} | ppl {val_ppl:.1f} | {(time.time() - start) / 60:.0f} min', flush=True)
        if run:
          run.log({'step': step, 'val/loss': val_loss, 'val/ppl': val_ppl})
        if val_loss < best:
          best = val_loss
          save_checkpoint(model, out_dir / 'best')
      if step % config.sample_every == 0:
        for prompt in config.sample_prompts:
          print('[sample]', generate(model, tokenizer, prompt, 40, temperature=0.9, top_p=0.9, top_k=0)[0][:110], flush=True)
        model.train()
      if step % config.save_every == 0:
        save_checkpoint(model, out_dir / 'steps' / f'step_{step}')

  val_loss, val_ppl = evaluate(model, val_loader)
  save_checkpoint(model, out_dir / 'final')
  tokenizer.save_pretrained(out_dir / 'final')
  print(f'{step:,} steps in {(time.time() - start) / 60:.0f} min | val_loss {val_loss:.4f} | ppl {val_ppl:.1f}')
  if run:
    run.summary.update({'final_val_loss': val_loss, 'final_val_ppl': val_ppl})
    run.finish()
  return val_loss
