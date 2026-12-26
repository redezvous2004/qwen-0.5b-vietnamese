"""Save a checkpoint folder as a Hugging Face Qwen2 model (loadable with AutoModelForCausalLM), and optionally push it to the Hub.

    python scripts/export_hf.py --checkpoint runs/final --out hf_export [--push user/name]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_vi.hf import to_hf_model  # noqa: E402
from qwen_vi.model import load_checkpoint  # noqa: E402
from qwen_vi.tokenizer import HUB_TOKENIZER  # noqa: E402


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--checkpoint', type=Path, required=True)
  parser.add_argument('--out', type=Path, default=Path('hf_export'))
  parser.add_argument('--tokenizer', default=HUB_TOKENIZER)
  parser.add_argument('--push', help='Hub repository; the token is read from the HF_TOKEN environment variable')
  parser.add_argument('--private', action='store_true')
  args = parser.parse_args()

  from transformers import AutoTokenizer
  hf = to_hf_model(load_checkpoint(args.checkpoint))
  hf.save_pretrained(args.out, safe_serialization=True)
  AutoTokenizer.from_pretrained(args.tokenizer).save_pretrained(args.out)
  print('saved', args.out)
  if args.push:
    from huggingface_hub import create_repo, upload_folder
    create_repo(args.push, private=args.private, exist_ok=True)
    upload_folder(folder_path=args.out, repo_id=args.push)
    print('pushed', args.push)


if __name__ == '__main__':
  main()
