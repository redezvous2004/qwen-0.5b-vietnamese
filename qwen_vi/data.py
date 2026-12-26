"""Pretraining data: a fixed number of tokens sampled from CulturaX (Vietnamese part), then packed into blocks."""
import multiprocessing as mp
import random
import shutil
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .text import clean_web, is_advertising

# Filled in every worker process by _init_worker.
_TOKENIZER = _COUNTER = _LOCK = None


def _init_worker(tokenizer_id, counter, lock):
  global _TOKENIZER, _COUNTER, _LOCK
  from transformers import AutoTokenizer
  _TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_id)
  _COUNTER, _LOCK = counter, lock


def _process_files(args):
  """One worker: row groups of its files in random order, cleaned, tokenized 500 documents at a time. The shared counter stops all
  workers once the target is reached; each kept document goes to validation with probability val_ratio."""
  import pyarrow.parquet as pq
  paths, index, out_dir, target, val_ratio, seed, batch = args
  rng = random.Random(seed + index)
  train_path, val_path = Path(out_dir) / f'part{index:02d}.train.txt', Path(out_dir) / f'part{index:02d}.val.txt'
  readers = {p: pq.ParquetFile(p) for p in paths}
  tasks = [(p, g) for p, f in readers.items() for g in range(f.metadata.num_row_groups)]
  rng.shuffle(tasks)
  stats = {'index': index, 'tokens': 0, 'kept': 0, 'skipped': 0, 'train': str(train_path), 'val': str(val_path)}
  buffer = []

  with open(train_path, 'w', encoding='utf-8') as train_file, open(val_path, 'w', encoding='utf-8') as val_file:
    def flush():
      if not buffer:
        return False
      lengths = [len(ids) + 1 for ids in _TOKENIZER(buffer, add_special_tokens=False)['input_ids']]  # + 1 for [EOS]
      with _LOCK:
        remaining = target - _COUNTER.value
        if remaining <= 0:
          return True
        take = used = 0
        for n in lengths:
          take, used = take + 1, used + n
          if used >= remaining:
            break
        _COUNTER.value += used
        full = _COUNTER.value >= target
      for text, n in zip(buffer[:take], lengths[:take]):
        (val_file if rng.random() < val_ratio else train_file).write(text + '\n')
        stats['tokens'] += n
        stats['kept'] += 1
      return full

    done = False
    for path, group in tasks:
      for raw in readers[path].read_row_group(group, columns=['text']).column(0).to_pylist():
        text = clean_web(raw)
        if not text or is_advertising(text):
          stats['skipped'] += 1
          continue
        buffer.append(text)
        if len(buffer) >= batch:
          done = flush()
          buffer.clear()
          if done:
            break
      if done:
        break
    if not done:
      flush()
  return stats


def sample_culturax(parquet_files, out_dir, tokenizer_id, target_tokens=500_000_000, val_ratio=0.02, seed=42, batch=500, workers=None):
  """Writes out_dir/train.txt and out_dir/val.txt (one cleaned document per line) holding target_tokens tokens in all."""
  out_dir = Path(out_dir)
  shards = out_dir / 'shards'
  shards.mkdir(parents=True, exist_ok=True)
  workers = min(workers or mp.cpu_count(), len(parquet_files))
  buckets = [parquet_files[i::workers] for i in range(workers)]
  counter, lock = mp.Value('q', 0), mp.Lock()
  jobs = [(b, i, shards, target_tokens, val_ratio, seed, batch) for i, b in enumerate(buckets)]
  with mp.Pool(workers, initializer=_init_worker, initargs=(tokenizer_id, counter, lock)) as pool:
    parts = sorted(pool.map(_process_files, jobs), key=lambda r: r['index'])
  for key in ('train', 'val'):
    with open(out_dir / f'{key}.txt', 'wb') as out:
      for part in parts:
        with open(part[key], 'rb') as f:
          shutil.copyfileobj(f, out, 1 << 20)
  shutil.rmtree(shards)
  return parts


class PackedTextDataset(Dataset):
  """Every document followed by [EOS], all concatenated and cut into blocks of block_size tokens (the incomplete end is dropped).

  Tokens are stored as int16 when the vocabulary fits (32,000 does): 2 bytes per token instead of 8. The tokenized result is cached
  next to the text file, because tokenizing 500 million tokens takes a while.
  """

  def __init__(self, txt_path, tokenizer, block_size: int, cache: bool = True, chunk: int = 10000):
    txt_path = Path(txt_path)
    cache_path = txt_path.parent / f'cache_{txt_path.name}.bs{block_size}.v{tokenizer.vocab_size}.pt'
    if cache and cache_path.exists():
      saved = torch.load(cache_path)
      self.data, self.block_size = saved['data'], saved['block_size']
    else:
      with open(txt_path, encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
      eos = tokenizer.eos_token_id
      assert eos is not None, 'the tokenizer has no eos_token_id'
      ids = []
      for i in range(0, len(lines), chunk):
        for doc in tokenizer(lines[i: i + chunk], add_special_tokens=False)['input_ids']:
          ids.extend(doc)
          ids.append(eos)
      store = torch.int16 if tokenizer.vocab_size <= 32767 else torch.int32
      ids = torch.tensor(ids, dtype=torch.int32).to(store)
      total = ids.numel() // block_size * block_size
      self.data, self.block_size = ids[:total].view(-1, block_size).contiguous(), block_size
      if cache:
        torch.save({'data': self.data, 'block_size': block_size}, cache_path)
    self.n_tokens = self.data.numel()

  def __len__(self):
    return self.data.shape[0]

  def __getitem__(self, idx):
    return self.data[idx].long()
