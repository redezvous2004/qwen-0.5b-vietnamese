"""Fine-tuning for sentence classification, used on UIT-VSFC (Vietnamese students' feedback: negative / neutral / positive).

The language model reads the sentence; the mean of its last hidden states over the real tokens goes to one linear layer. All weights
are trained. With right padding and causal attention the real tokens never see the padding, so no attention mask is needed.
"""
import copy
import math
import random
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

from .text import normalize_prompt

# Files of the official loader (huggingface.co/datasets/uitnlp/vietnamese_students_feedback): one sentence or label per line.
VSFC_FILES = {
    'train': {'sentences': '1nzak5OkrheRV1ltOGCXkT671bmjODLhP', 'sentiments': '1ye-gOZIBqXdKOoi_YxvpT6FeRNmViPPv'},
    'dev': {'sentences': '1sMJSR3oRfPc3fe1gK-V3W5F24tov_517', 'sentiments': '1GiY1AOp41dLXIIkgES4422AuDwmbUseL'},
    'test': {'sentences': '1aNMOeZZbNwSRkjyCWAGtNCMa3YrshR-n', 'sentiments': '1vkQS5gI0is4ACU58-AbWusnemw7KZNfO'},
}
VSFC_LABELS = ['negative', 'neutral', 'positive']


def load_vsfc(folder='data/vsfc'):
  """{'train': (sentences, labels), 'dev': ..., 'test': ...}, downloaded once into folder."""
  folder = Path(folder)
  folder.mkdir(parents=True, exist_ok=True)
  splits = {}
  for split, files in VSFC_FILES.items():
    columns = {}
    for name, file_id in files.items():
      path = folder / f'{split}_{name}.txt'
      if not path.exists():
        urllib.request.urlretrieve(f'https://drive.google.com/uc?id={file_id}&export=download', path)
      columns[name] = path.read_text(encoding='utf-8').splitlines()
    sentences = [s.strip() for s in columns['sentences']]
    labels = [int(x) for x in columns['sentiments'] if x.strip()]
    assert len(sentences) == len(labels), (split, len(sentences), len(labels))
    splits[split] = (sentences, labels)
  return splits


class SequenceClassifier(nn.Module):
  def __init__(self, backbone, num_labels: int):
    super().__init__()
    self.backbone = backbone
    self.head = nn.Linear(backbone.config.hidden_size, num_labels)
    nn.init.normal_(self.head.weight, std=0.02)
    nn.init.zeros_(self.head.bias)

  def forward(self, tokens, lengths):
    hidden = self.backbone.hidden_states(tokens)
    mask = (torch.arange(tokens.shape[1], device=tokens.device)[None] < lengths[:, None]).unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(1) / lengths[:, None].to(hidden.dtype)
    return self.head(pooled.float())


def encode(tokenizer, sentences, max_length=128):
  return [tokenizer.encode(normalize_prompt(s), add_special_tokens=False)[:max_length] or [tokenizer.eos_token_id] for s in sentences]


def batches(encoded, labels, batch_size, pad_id, shuffle=False, rng=None):
  order = list(range(len(encoded)))
  if shuffle:
    rng.shuffle(order)
  for i in range(0, len(order), batch_size):
    rows = order[i: i + batch_size]
    lengths = torch.tensor([len(encoded[r]) for r in rows])
    tokens = torch.full((len(rows), int(lengths.max())), pad_id, dtype=torch.long)
    for j, r in enumerate(rows):
      tokens[j, : len(encoded[r])] = torch.tensor(encoded[r])
    yield tokens, lengths, torch.tensor([labels[r] for r in rows])


def macro_f1(labels, predictions, num_labels):
  scores = []
  for c in range(num_labels):
    tp = sum(1 for y, p in zip(labels, predictions) if y == c and p == c)
    fp = sum(1 for y, p in zip(labels, predictions) if y != c and p == c)
    fn = sum(1 for y, p in zip(labels, predictions) if y == c and p != c)
    scores.append(2 * tp / max(1, 2 * tp + fp + fn))
  return sum(scores) / num_labels


def half_dtype(device):
  """bfloat16 where the GPU has it (Ampere and later), float16 otherwise (T4)."""
  if device.type != 'cuda':
    return None
  return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


@torch.no_grad()
def predict(model, encoded, pad_id, batch_size=64):
  model.eval()
  device = next(model.parameters()).device
  dtype = half_dtype(device)
  out = []
  for tokens, lengths, _ in batches(encoded, [0] * len(encoded), batch_size, pad_id):
    with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
      out.extend(model(tokens.to(device), lengths.to(device)).argmax(-1).tolist())
  return out


def finetune(backbone, tokenizer, data, pad_id, epochs=3, lr=2e-5, batch_size=32, micro_batch=None, warmup=0.1, weight_decay=0.01,
             max_length=128, seed=0, log=print):
  """Trains on data['train'], keeps the epoch with the best macro-F1 on data['dev'], and scores it on data['test'].

  Each optimizer step sees batch_size sentences. They go through the model micro_batch at a time with the gradients summed, which
  gives the same step with less memory (a 0.5B model at batch 32 does not fit a 16 GB T4).
  """
  micro_batch = micro_batch or batch_size
  torch.manual_seed(seed)
  rng = random.Random(seed)
  device = next(backbone.parameters()).device
  model = SequenceClassifier(backbone, len(VSFC_LABELS)).to(device)
  encoded = {split: encode(tokenizer, sentences, max_length) for split, (sentences, _) in data.items()}
  labels = {split: y for split, (_, y) in data.items()}
  steps = epochs * math.ceil(len(encoded['train']) / batch_size)
  optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
  warmup_steps = int(steps * warmup)
  scheduler = torch.optim.lr_scheduler.LambdaLR(
      optimizer, lambda s: s / max(1, warmup_steps) if s < warmup_steps else max(0.0, (steps - s) / max(1, steps - warmup_steps)))
  dtype = half_dtype(device)
  scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
  best, history, start = None, [], time.time()
  for epoch in range(epochs):
    model.train()
    for tokens, lengths, y in batches(encoded['train'], labels['train'], batch_size, pad_id, shuffle=True, rng=rng):
      for i in range(0, len(y), micro_batch):
        part = lengths[i: i + micro_batch]
        with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
          logits = model(tokens[i: i + micro_batch, : int(part.max())].to(device), part.to(device))
          loss = F.cross_entropy(logits, y[i: i + micro_batch].to(device), reduction='sum') / len(y)
        scaler.scale(loss).backward()
      scaler.unscale_(optimizer)
      torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
      scaler.step(optimizer)
      scaler.update()
      optimizer.zero_grad(set_to_none=True)
      scheduler.step()
    dev = predict(model, encoded['dev'], pad_id)
    score = {'epoch': epoch + 1, 'dev_accuracy': sum(p == t for p, t in zip(dev, labels['dev'])) / len(dev),
             'dev_macro_f1': macro_f1(labels['dev'], dev, len(VSFC_LABELS)), 'minutes': round((time.time() - start) / 60, 1)}
    history.append(score)
    log(score)
    if best is None or score['dev_macro_f1'] > best[0]:
      best = (score['dev_macro_f1'], copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()}), epoch + 1)
  model.load_state_dict(best[1])
  test = predict(model, encoded['test'], pad_id)
  return {'seed': seed, 'best_epoch': best[2], 'history': history,
          'test_accuracy': sum(p == t for p, t in zip(test, labels['test'])) / len(test),
          'test_macro_f1': macro_f1(labels['test'], test, len(VSFC_LABELS))}
