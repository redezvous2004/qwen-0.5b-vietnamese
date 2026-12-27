"""Evaluate the pretrained model as a language model, and compare it with Qwen2.5-0.5B on the same text.

    python scripts/evaluate_lm.py --checkpoint runs/final --val data/val.txt --out results/language_model.json

Measures, for each model and each text set: bits per character (comparable across tokenizers), perplexity per token, tokens per
character. Text sets: held-out CulturaX documents (same source as the pretraining data) and Vietnamese Wikipedia articles (another
source), both cleaned like the pretraining data (lower case, no symbols). Then generation: repetition and variety of continuations.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_vi.evaluate import distinct, language_model_scores, negative_log_likelihood, repetition, token_stream  # noqa: E402
from qwen_vi.generate import DECODING, generate_ids  # noqa: E402
from qwen_vi.hf import load_hf, load_model  # noqa: E402
from qwen_vi.model import count_params  # noqa: E402
from qwen_vi.text import clean_web  # noqa: E402
from qwen_vi.tokenizer import HUB_TOKENIZER  # noqa: E402


def read_lines(path, count, skip=0):
  out = []
  with open(path, encoding='utf-8') as f:
    for i, line in enumerate(f):
      if i >= skip and line.strip():
        out.append(line.strip())
      if len(out) >= count:
        break
  return out


def generation_scores(model, tokenizer, prompts, max_new_tokens, examples=3):
  scores = {}
  for name, decoding in DECODING.items():
    texts, start = [], time.time()
    for i, prompt in enumerate(prompts):
      generator = torch.Generator(device=next(model.parameters()).device).manual_seed(i)
      new = generate_ids(model, tokenizer.encode(prompt, add_special_tokens=False), max_new_tokens, tokenizer.eos_token_id, generator, **decoding)
      texts.append(tokenizer.decode(new, skip_special_tokens=True))
    scores[name] = {'repetition_4gram': round(statistics.mean(repetition(t) for t in texts), 4), 'distinct_2': round(distinct(texts), 4),
                    'mean_words': round(statistics.mean(len(t.split()) for t in texts), 1), 'seconds': round(time.time() - start),
                    'examples': [prompts[i] + ' | ' + texts[i] for i in range(min(examples, len(prompts)))]}
    print(name, {k: v for k, v in scores[name].items() if k != 'examples'}, flush=True)
  return scores


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--checkpoint', nargs='+', required=True,
                      help='checkpoint folders or Hub repositories (KienCAS/qwen-0.5b-vi-base); the first is the main one')
  parser.add_argument('--val', type=Path, required=True, help='val.txt written by prepare_data.py')
  parser.add_argument('--tokenizer', default=HUB_TOKENIZER)
  parser.add_argument('--compare', default='Qwen/Qwen2.5-0.5B')
  parser.add_argument('--documents', type=int, default=2000)
  parser.add_argument('--wiki', type=int, default=1000)
  parser.add_argument('--prompts', type=int, default=100)
  parser.add_argument('--max-new-tokens', type=int, default=60)
  parser.add_argument('--out', type=Path, default=Path('results/language_model.json'))
  args = parser.parse_args()

  from datasets import load_dataset
  from transformers import AutoTokenizer
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  # Each finished part is saved at once next to --out, and a rerun starts from there: a lost Colab runtime costs one part, not all.
  partial = args.out.with_suffix('.partial.json')
  results = json.loads(partial.read_text(encoding='utf-8')) if partial.exists() else {}
  results.setdefault('device', torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu')

  def save():
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text(json.dumps(results, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')

  tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

  # Whole validation file, packed like during pretraining (float16, for speed), for every checkpoint.
  results.setdefault('whole_validation', {})
  todo = [source for source in args.checkpoint if source not in results['whole_validation']]
  ids = token_stream(tokenizer, read_lines(args.val, 10 ** 9), tokenizer.eos_token_id)[0] if todo else None
  for source in todo:
    model = load_model(source, device)
    nats, tokens = negative_log_likelihood(model, ids, 512, 16, half=True)
    results['whole_validation'][source] = {'tokens': tokens, 'loss_per_token': round(nats / tokens, 4),
                                                'perplexity_per_token': round(2.718281828 ** (nats / tokens), 2)}
    print(source, results['whole_validation'][source], flush=True)
    save()
    del model

  culturax = read_lines(args.val, args.documents)
  wiki = load_dataset('vietgpt/wikipedia_vi', split='train')
  wiki = [t for t in (clean_web(str(x)) for x in wiki.select(range(len(wiki) - 2 * args.wiki, len(wiki)))['text']) if t][: args.wiki]
  prompts = [' '.join(line.split()[:8]) for line in read_lines(args.val, args.prompts, skip=args.documents)]
  results['text_sets'] = {'culturax_validation': f'first {len(culturax)} documents of val.txt',
                          'wikipedia': f'{len(wiki)} of the last articles of vietgpt/wikipedia_vi, cleaned like the pretraining data'}

  models = {'ours': (lambda: load_model(args.checkpoint[0], device), tokenizer)}
  if args.compare:
    models[args.compare] = (lambda: load_hf(args.compare, device=device), AutoTokenizer.from_pretrained(args.compare))
  for name, (load, tok) in models.items():
    entry = results.setdefault(name, {})
    if 'generation' in entry:
      continue
    model = load()
    entry['parameters'] = count_params(model)
    separator = tok.eos_token_id
    for set_name, texts in (('culturax_validation', culturax), ('wikipedia', wiki)):
      if set_name not in entry:
        entry[set_name] = language_model_scores(model, tok, texts, separator, window=512, batch_size=8)
        print(name, set_name, entry[set_name], flush=True)
        save()
    entry['generation'] = generation_scores(model, tok, prompts, args.max_new_tokens)
    save()
    del model
    if device == 'cuda':
      torch.cuda.empty_cache()

  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
  partial.unlink(missing_ok=True)
  print('saved', args.out)


if __name__ == '__main__':
  main()
