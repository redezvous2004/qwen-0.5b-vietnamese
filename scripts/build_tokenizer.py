"""Train the 32k byte-level BPE tokenizer on Vietnamese Wikipedia.

    python scripts/build_tokenizer.py --out tokenizer
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_vi.text import clean_wiki  # noqa: E402
from qwen_vi.tokenizer import fertility, train_bpe, wrap  # noqa: E402


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--out', type=Path, default=Path('tokenizer'))
  parser.add_argument('--vocab-size', type=int, default=32000)
  parser.add_argument('--max-articles', type=int)
  args = parser.parse_args()

  from datasets import load_dataset
  articles = load_dataset('vietgpt/wikipedia_vi', split='train')['text'][: args.max_articles]
  args.out.mkdir(parents=True, exist_ok=True)
  corpus = args.out / 'corpus_clean.txt'
  kept = 0
  with open(corpus, 'w', encoding='utf-8') as f:
    for article in articles:
      for line in str(article).splitlines():
        line = clean_wiki(line)
        if line:
          f.write(line + '\n')
          kept += 1
  print(f'{len(articles):,} articles -> {kept:,} lines in {corpus}')
  train_bpe([corpus], args.out / 'tokenizer.json', args.vocab_size)
  tokenizer = wrap(args.out / 'tokenizer.json')
  tokenizer.save_pretrained(args.out)
  sample = ['Tiếng Việt là ngôn ngữ của người Việt.', 'Hệ thống thanh điệu tiếng Việt có 6 thanh.']
  print(f'vocabulary {len(tokenizer):,} | {fertility(tokenizer, sample):.2f} tokens per word on two test sentences')


if __name__ == '__main__':
  main()
