"""Continue a Vietnamese text with a checkpoint folder (config.json + qwen-0.5B.bin).

    python scripts/generate.py --checkpoint runs/final "hà nội là thủ đô của"
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_vi.generate import DECODING, generate  # noqa: E402
from qwen_vi.model import load_checkpoint  # noqa: E402
from qwen_vi.text import normalize_prompt  # noqa: E402
from qwen_vi.tokenizer import HUB_TOKENIZER  # noqa: E402


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('prompt')
  parser.add_argument('--checkpoint', type=Path, required=True)
  parser.add_argument('--tokenizer', default=HUB_TOKENIZER)
  parser.add_argument('--decoding', choices=list(DECODING), default='sampling')
  parser.add_argument('--max-new-tokens', type=int, default=60)
  parser.add_argument('--seed', type=int, default=0)
  args = parser.parse_args()

  from transformers import AutoTokenizer
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  model = load_checkpoint(args.checkpoint, device)
  tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
  text, speed = generate(model, tokenizer, normalize_prompt(args.prompt), args.max_new_tokens, seed=args.seed, **DECODING[args.decoding])
  print(text)
  print(f'({speed:.0f} tokens/s)', file=sys.stderr)


if __name__ == '__main__':
  main()
