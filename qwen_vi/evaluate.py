"""Language-model evaluation that does not depend on the tokenizer, and simple measures of generated text.

Perplexity per token cannot compare two models whose tokenizers cut the text differently: a tokenizer that makes more, shorter
tokens gets an easier task per token. Bits per character divide the total information (negative log-likelihood of the whole text,
in bits) by the number of characters, which is the same for both models.
"""
import math
from collections import Counter

import torch
from torch.nn import functional as F


def token_stream(tokenizer, texts, separator_id):
  """All documents tokenized and joined by separator_id, as during pretraining. Returns (ids, characters), the separator counting
  as one character."""
  ids, characters = [], 0
  for text in texts:
    ids.extend(tokenizer.encode(text, add_special_tokens=False))
    ids.append(separator_id)
    characters += len(text) + 1
  return ids, characters


@torch.no_grad()
def negative_log_likelihood(model, ids, window=512, batch_size=8, half=False):
  """Total NLL in nats of ids[1:], read in windows of `window` tokens that overlap by one token, so that every token after the first
  is predicted exactly once (the context restarts at each window). half=True computes in float16 on a GPU, faster but less exact.
  Returns (nats, predicted tokens)."""
  device = next(model.parameters()).device
  ids = torch.tensor(ids, dtype=torch.long)
  starts = list(range(0, len(ids) - 1, window - 1))
  total, count = 0.0, 0
  for b in range(0, len(starts), batch_size):
    chunks = [ids[s: s + window] for s in starts[b: b + batch_size]]
    length = max(len(c) for c in chunks)
    batch = torch.zeros(len(chunks), length, dtype=torch.long)
    labels = torch.full((len(chunks), length), -100, dtype=torch.long)
    for row, chunk in enumerate(chunks):
      batch[row, : len(chunk)] = chunk
      labels[row, : len(chunk)] = chunk
    batch, labels = batch.to(device), labels.to(device)
    with torch.autocast(device.type, dtype=torch.float16, enabled=half and device.type == 'cuda'):
      logits = model(batch)[0]
    nll = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100,
                          reduction='sum')
    total += nll.item()
    count += int((labels[:, 1:] != -100).sum())
  return total, count


def language_model_scores(model, tokenizer, texts, separator_id, window=512, batch_size=8, half=False):
  """Bits per character, perplexity per token and tokens per character of a list of documents."""
  ids, characters = token_stream(tokenizer, texts, separator_id)
  nats, tokens = negative_log_likelihood(model, ids, window, batch_size, half)
  return {'documents': len(texts), 'characters': characters, 'tokens': len(ids), 'tokens_per_character': round(len(ids) / characters, 4),
          'loss_per_token': round(nats / tokens, 4), 'perplexity_per_token': round(math.exp(nats / tokens), 2),
          'bits_per_character': round(nats / math.log(2) / characters, 4)}


def ngrams(words, n):
  return [tuple(words[i: i + n]) for i in range(len(words) - n + 1)]


def repetition(text: str, n: int = 4) -> float:
  """Share of the word n-grams of a text that already appeared earlier in it: 0 for no loop, close to 1 for a text stuck in a loop."""
  grams = ngrams(text.split(), n)
  if not grams:
    return 0.0
  seen, repeated = set(), 0
  for gram in grams:
    repeated += gram in seen
    seen.add(gram)
  return repeated / len(grams)


def distinct(texts, n: int = 2) -> float:
  """Distinct word n-grams / all word n-grams over a set of texts: higher means more varied text."""
  counts = Counter(g for t in texts for g in ngrams(t.split(), n))
  return len(counts) / max(1, sum(counts.values()))
