"""Fine-tune on UIT-VSFC sentiment (3 classes) and score on its test set, with several seeds.

    python scripts/finetune_vsfc.py --model ours --out results/vsfc_ours.json   # KienCAS/qwen-0.5b-vi-base, or --checkpoint runs/final
    python scripts/finetune_vsfc.py --model random ...                          # same architecture, no pretraining
    python scripts/finetune_vsfc.py --model qwen ...                            # Qwen/Qwen2.5-0.5B, same recipe
    python scripts/finetune_vsfc.py --model tfidf ...                           # word TF-IDF + logistic regression
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_vi.finetune import VSFC_LABELS, finetune, load_vsfc, macro_f1  # noqa: E402
from qwen_vi.hf import hub_config, load_hf, load_model  # noqa: E402
from qwen_vi.model import Model, ModelConfig  # noqa: E402
from qwen_vi.text import normalize_prompt  # noqa: E402
from qwen_vi.tokenizer import HUB_TOKENIZER  # noqa: E402


def tfidf(data, seed):
  from sklearn.feature_extraction.text import TfidfVectorizer
  from sklearn.linear_model import LogisticRegression
  vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
  x = {s: [normalize_prompt(t) for t in data[s][0]] for s in data}
  best = None
  for c in (1, 3, 10, 30):
    model = LogisticRegression(C=c, max_iter=2000, random_state=seed).fit(vectorizer.fit_transform(x['train']), data['train'][1])
    dev = model.predict(vectorizer.transform(x['dev'])).tolist()
    score = macro_f1(data['dev'][1], dev, len(VSFC_LABELS))
    if best is None or score > best[0]:
      best = (score, c, model.predict(vectorizer.transform(x['test'])).tolist())
  test = best[2]
  return {'seed': seed, 'C': best[1], 'dev_macro_f1': best[0], 'test_accuracy': sum(p == t for p, t in zip(test, data['test'][1])) / len(test),
          'test_macro_f1': macro_f1(data['test'][1], test, len(VSFC_LABELS))}


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--model', choices=['ours', 'random', 'qwen', 'tfidf'], required=True)
  parser.add_argument('--checkpoint', default='KienCAS/qwen-0.5b-vi-base',
                      help='checkpoint folder or Hub repository of our model (also gives the configuration for --model random)')
  parser.add_argument('--tokenizer', default=HUB_TOKENIZER)
  parser.add_argument('--qwen', default='Qwen/Qwen2.5-0.5B')
  parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
  parser.add_argument('--epochs', type=int, default=3)
  parser.add_argument('--lr', type=float, default=2e-5)
  parser.add_argument('--batch-size', type=int, default=32, help='sentences per optimizer step')
  parser.add_argument('--micro-batch', type=int, default=8, help='sentences per forward pass; gradients are summed up to --batch-size')
  parser.add_argument('--data', type=Path, default=Path('data/vsfc'))
  parser.add_argument('--out', type=Path, required=True)
  args = parser.parse_args()

  data = load_vsfc(args.data)
  print({s: len(v[0]) for s, v in data.items()})
  # Each finished seed is saved at once next to --out, and a rerun skips it: a lost Colab runtime costs one seed, not all.
  partial = args.out.with_suffix('.partial.json')
  runs = json.loads(partial.read_text(encoding='utf-8')) if partial.exists() else []
  done = {r['seed'] for r in runs}
  todo = [seed for seed in args.seeds if seed not in done]
  if args.model == 'tfidf':
    runs += [tfidf(data, seed) for seed in todo]
  else:
    from transformers import AutoTokenizer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(args.qwen if args.model == 'qwen' else args.tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for seed in todo:
      torch.manual_seed(seed)
      if args.model == 'ours':
        backbone = load_model(args.checkpoint, device)
      elif args.model == 'random':
        folder = Path(args.checkpoint)
        config = ModelConfig.load(folder / 'config.json') if folder.is_dir() else hub_config(args.checkpoint)
        backbone = Model(config).to(device)
      else:
        backbone = load_hf(args.qwen, device=device)
      run = finetune(backbone, tokenizer, data, pad_id, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                     micro_batch=args.micro_batch, seed=seed)
      print(seed, {k: v for k, v in run.items() if k != 'history'}, flush=True)
      runs.append(run)
      partial.parent.mkdir(parents=True, exist_ok=True)
      partial.write_text(json.dumps(runs) + '\n', encoding='utf-8')
      del backbone
      if device == 'cuda':
        torch.cuda.empty_cache()
  summary = {key: {'mean': round(statistics.mean(r[key] for r in runs), 4), 'std': round(statistics.pstdev(r[key] for r in runs), 4)}
             for key in ('test_accuracy', 'test_macro_f1')}
  result = {'model': args.model, 'sizes': {s: len(v[0]) for s, v in data.items()}, 'settings': vars(args) | {'out': str(args.out),
            'data': str(args.data)}, 'summary': summary, 'runs': runs}
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
  partial.unlink(missing_ok=True)
  print(args.model, summary)


if __name__ == '__main__':
  main()
