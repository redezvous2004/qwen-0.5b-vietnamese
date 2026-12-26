"""Sample about 500 million tokens of cleaned Vietnamese text from CulturaX (needs a Hugging Face login: the dataset is gated).

    python scripts/prepare_data.py --out data --files 4
"""
import argparse
import glob
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_vi.data import sample_culturax  # noqa: E402
from qwen_vi.tokenizer import HUB_TOKENIZER  # noqa: E402


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--out', type=Path, default=Path('data'))
  parser.add_argument('--files', type=int, default=4, help='number of CulturaX vi parquet files drawn at random (1.6 GB each)')
  parser.add_argument('--tokens', type=int, default=500_000_000)
  parser.add_argument('--tokenizer', default=HUB_TOKENIZER)
  parser.add_argument('--seed', type=int, default=42)
  args = parser.parse_args()

  from huggingface_hub import HfFileSystem, snapshot_download
  files = sorted(f for f in HfFileSystem().ls('datasets/uonlp/CulturaX/vi', detail=False) if f.endswith('.parquet'))
  chosen = sorted(random.Random(args.seed).sample(files, args.files))
  patterns = [f.split('uonlp/CulturaX/', 1)[1] for f in chosen]
  local = sorted(glob.glob(str(Path(snapshot_download('uonlp/CulturaX', repo_type='dataset', allow_patterns=patterns)) / 'vi' / '*.parquet')))
  parts = sample_culturax(local, args.out, args.tokenizer, args.tokens, seed=args.seed)
  for p in parts:
    print(f"part {p['index']:02d}: {p['tokens']:>12,} tokens | kept {p['kept']:>8,} | skipped {p['skipped']:>8,}")
  print(f"total {sum(p['tokens'] for p in parts):,} tokens -> {args.out / 'train.txt'}, {args.out / 'val.txt'}")


if __name__ == '__main__':
  main()
