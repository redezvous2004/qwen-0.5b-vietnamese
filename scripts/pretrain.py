"""Pretrain the 0.5B model from scratch: 29,902 optimizer steps of 16,384 tokens (1.8 steps per second on one A100 80 GB).

    python scripts/pretrain.py --data data --out runs
"""
import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_vi.data import PackedTextDataset  # noqa: E402
from qwen_vi.model import Model, ModelConfig, count_params  # noqa: E402
from qwen_vi.pretrain import TrainConfig, pretrain  # noqa: E402
from qwen_vi.tokenizer import HUB_TOKENIZER  # noqa: E402


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--data', type=Path, default=Path('data'))
  parser.add_argument('--out', type=Path, default=Path('runs'))
  parser.add_argument('--tokenizer', default=HUB_TOKENIZER)
  parser.add_argument('--wandb-project')
  parser.add_argument('--tiny', action='store_true', help='a 2-layer model, to check that everything runs on a CPU')
  args = parser.parse_args()

  from transformers import AutoTokenizer
  config = TrainConfig(wandb_project=args.wandb_project)
  random.seed(config.seed)
  torch.manual_seed(config.seed)
  tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
  size = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, intermediate_size=128) if args.tiny else {}
  model_config = ModelConfig(vocab_size=tokenizer.vocab_size, bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
                             pad_token_id=tokenizer.pad_token_id, max_position_embeddings=max(4096, config.block_size),
                             max_batch_size=config.batch_size, **size)
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  model = Model(model_config).to(device)
  train_set = PackedTextDataset(args.data / 'train.txt', tokenizer, config.block_size)
  val_set = PackedTextDataset(args.data / 'val.txt', tokenizer, config.block_size)
  print(f'{count_params(model):,} parameters | train {train_set.n_tokens:,} tokens | validation {val_set.n_tokens:,} tokens')
  pretrain(model, tokenizer, train_set, val_set, config, args.out)


if __name__ == '__main__':
  main()
