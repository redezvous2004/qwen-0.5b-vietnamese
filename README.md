# qwen-0.5b-vietnamese

A 0.5B-parameter Qwen2-style language model pretrained **from scratch** on 500 million tokens of Vietnamese, with its own
32k-token tokenizer. Everything is written by hand in PyTorch (attention, RoPE, RMSNorm, SwiGLU, KV cache, training loop) and
checked against the Hugging Face implementation of Qwen2: the same weights give the same logits.

| | |
|---|---|
| Parameters | 501,568,512 |
| Tokenizer | byte-level BPE, 32,000 tokens, trained on Vietnamese Wikipedia: [`KienCAS/vietnamese-bpe-32k`](https://huggingface.co/KienCAS/vietnamese-bpe-32k) |
| Pretraining data | 500,004,524 tokens sampled from 4 files of CulturaX (Vietnamese) |
| Compute | one A100 80 GB, about 4.6 hours |
| Weights | [`KienCAS/qwen-0.5b-vi-base`](https://huggingface.co/KienCAS/qwen-0.5b-vi-base) (Hugging Face format, `AutoModelForCausalLM`) |

This is a **base** model: it continues text, it does not follow instructions. It has only seen lower-case text without symbols
(see [Data](#data)), so its prompts should be written the same way.

## Model

Decoder-only transformer with the Qwen2 layout:

| Setting | Value |
|---|---|
| Layers | 24 |
| Hidden size | 1024 |
| Attention | grouped-query: 16 query heads, 4 key/value heads, head size 64, bias on Q/K/V |
| MLP | SwiGLU, 5504 hidden units |
| Position | rotary embeddings, base 1,000,000 |
| Normalisation | RMSNorm before attention and before the MLP |
| Embeddings | tied input and output, vocabulary 32,000 |
| Context | trained on 512-token blocks |

`qwen_vi/model.py` holds the whole model. `qwen_vi/hf.py` converts weights in both directions between it and
`transformers.Qwen2ForCausalLM`; the tests check that both give the same logits, and the pretraining notebook loads the released
Qwen2.5-0.5B into this code and gets exactly the same logits as Hugging Face (largest difference 0).

## Data

**Tokenizer.** Byte-level BPE with 32,000 tokens and the specials `[UNK] [PAD] [BOS] [EOS] [MASK]`, trained on
`vietgpt/wikipedia_vi` after NFC normalisation and cleaning (3,187,207 of 4,036,837 lines kept).

**Pretraining text.** Four random files of the Vietnamese part of CulturaX (`uonlp/CulturaX`, gated on Hugging Face). Each document
is lower-cased, stripped of symbols other than letters, digits and basic punctuation, and dropped if it is shorter than 50
characters or looks like an advertisement. Documents are sampled until 500,004,524 tokens; 2 % of them go to validation. The text is
then tokenized, joined with `[EOS]` between documents and cut into 512-token blocks:

| Split | Blocks | Tokens |
|---|---|---|
| train | 956,874 | 489,919,488 |
| validation | 19,696 | 10,084,352 |

Web text keeps some spam and adult content even after the filters; the data itself is not in this repository.

## Pretraining

AdamW (betas 0.9 / 0.95, weight decay 0.01), learning rate 3e-4 with 3 % warm-up and cosine decay to 10 %, bfloat16, batch of
8 × 512 tokens with 4 accumulation steps (16,384 tokens per step), one pass over the data: 29,902 steps. On one A100 80 GB this ran
at 1.79 steps per second, about 29,300 tokens per second.

Validation loss (50 validation batches, cross-entropy per token):

| Step | 500 | 2,000 | 5,000 | 10,000 | 15,000 | 20,000 | 25,500 |
|---|---|---|---|---|---|---|---|
| Loss | 5.149 | 3.706 | 3.289 | 3.058 | 2.931 | 2.830 | 2.762 |
| Perplexity | 172.2 | 40.7 | 26.8 | 21.3 | 18.7 | 16.9 | 15.8 |

The loss was still going down when the data ran out: the model is limited by its 500 million tokens, not by its size.

## Evaluation

All numbers below were measured on one Colab T4 GPU with the released weights
([`KienCAS/qwen-0.5b-vi-base`](https://huggingface.co/KienCAS/qwen-0.5b-vi-base)). The raw results are in [`results/`](results).

### Language model

`scripts/evaluate_lm.py` scores our model and [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) on the same text: the first
2,000 documents of the held-out CulturaX validation file and 1,000 Vietnamese Wikipedia articles (`vietgpt/wikipedia_vi`), both cleaned like
the pretraining data. **Bits per character** do not depend on the tokenizer, so they are the fair comparison between two models that cut the
text differently; perplexity per token is not comparable across tokenizers.

| | Ours | Qwen2.5-0.5B |
|---|---|---|
| Parameters | 501.6 M | 494.0 M |
| CulturaX validation (6.85 M characters): **bits per character** | **1.063** | 1.304 |
| tokens per character | 0.259 | 0.292 |
| perplexity per token | 17.2 | 22.1 |
| Wikipedia (2.03 M characters): **bits per character** | **1.220** | 1.292 |
| tokens per character | 0.263 | 0.296 |
| perplexity per token | 25.0 | 20.6 |

**Read this comparison with care.** Both text sets are in the form our model was trained on: lower case, no symbols. Qwen2.5 was trained on
ordinary text with capitals and punctuation, so this form is unusual for it, and the gap would be smaller (or reversed) on raw text. What
the table does show: on text in this form our model needs 11 % fewer tokens and fewer bits per character, with the largest gap on CulturaX,
the distribution it was trained on (1.06 against 1.30 bits), and a small one on Wikipedia (1.22 against 1.29).

**Whole validation file**, packed in blocks of 512 tokens as during pretraining (10,084,704 tokens, float16): loss **2.819** per token,
perplexity 16.8. The losses in the [Pretraining](#pretraining) table were computed on 50 batches (204,800 tokens) in bfloat16, so they differ
slightly.

**Generation.** Continuations of 60 tokens for 100 held-out sentence starts, scored by the share of repeated 4-grams (lower is better) and
the share of distinct word pairs (distinct-2, higher is better):

| Decoding | Ours: repeated 4-grams | Ours: distinct-2 | Qwen2.5: repeated 4-grams | Qwen2.5: distinct-2 |
|---|---|---|---|---|
| greedy | 0.502 | 0.372 | 0.374 | 0.446 |
| greedy, repetition penalty 1.2 | 0.275 | 0.543 | 0.042 | 0.748 |
| sampling (T 0.8, top-k 50, top-p 0.9, penalty 1.1) | 0.058 | 0.781 | 0.025 | 0.838 |
| sampling (T 1.0, top-k 100, top-p 0.95, penalty 1.1) | 0.027 | 0.833 | 0.006 | 0.917 |

Our model loops more than Qwen2.5, above all with greedy decoding: on prompts full of numbers (dates, counters) it repeats the same number
pattern. With sampling the repetition drops to a few percent. Use sampling.

### Fine-tuning: UIT-VSFC sentiment

`scripts/finetune_vsfc.py` fine-tunes on [UIT-VSFC](https://nlp.uit.edu.vn/datasets) (Vietnamese students' feedback, 3 classes: negative,
neutral, positive; 11,426 train, 1,583 dev, 3,166 test sentences). The whole network is trained with a linear head on the mean of the last
hidden states: 3 epochs, learning rate 2e-5, 32 sentences per step (8 per forward pass), float16, the epoch kept by dev macro-F1.
The same recipe runs on our model, on the same architecture with random weights, and on Qwen2.5-0.5B. Test set, mean ± standard deviation
over 3 seeds:

| Model | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF (words, 1–2 grams) + logistic regression | 0.8977 | 0.7159 |
| Our architecture, random weights (no pretraining) | 0.8802 ± 0.0001 | 0.6785 ± 0.0056 |
| Qwen2.5-0.5B | 0.9163 ± 0.0035 | 0.7716 ± 0.0055 |
| **Ours** | **0.9205 ± 0.0005** | **0.7810 ± 0.0076** |

- **Pretraining is what makes the model useful**: the same network without it is worse than TF-IDF (macro-F1 0.68 against 0.72); with it,
  macro-F1 rises by 0.10.
- **Ours and Qwen2.5-0.5B are close**, ours slightly ahead (macro-F1 0.781 against 0.772, a gap about the size of the spread between
  seeds). Qwen2.5 was pretrained on far more text, but the sentences are fed in lower case for both models, which suits ours better.
- Macro-F1 is far below accuracy because the neutral class is rare (5 % of the test set) and hard for every model.

[`notebooks/05_evaluation_and_finetuning.ipynb`](notebooks/05_evaluation_and_finetuning.ipynb) runs both scripts on Colab.

## Use

```bash
pip install -r requirements.txt
```

With Hugging Face `transformers`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained('KienCAS/vietnamese-bpe-32k')
model = AutoModelForCausalLM.from_pretrained('KienCAS/qwen-0.5b-vi-base')
ids = tokenizer('hà nội là thủ đô của', return_tensors='pt').input_ids
print(tokenizer.decode(model.generate(ids, max_new_tokens=40, do_sample=True, top_p=0.9, repetition_penalty=1.2)[0]))
```

With the code in this repository:

```python
from qwen_vi import generate
from qwen_vi.hf import load_model
from qwen_vi.tokenizer import HUB_TOKENIZER
from transformers import PreTrainedTokenizerFast

model = load_model('KienCAS/qwen-0.5b-vi-base')          # or a checkpoint folder: runs/final
tokenizer = PreTrainedTokenizerFast.from_pretrained(HUB_TOKENIZER)
text, speed = generate(model, tokenizer, 'hà nội là thủ đô của', max_new_tokens=40, top_p=0.9, temperature=0.8)
print(text)
```

Continuations from the released weights (30 new tokens; the first two sample with temperature 0.8, top-k 50, top-p 0.9,
repetition penalty 1.1 and seeds 0 and 1, the last is greedy with repetition penalty 1.2):

> **hà nội là thủ đô của** việt nam. là thủ phủ của tỉnh hà nam trung quốc, với vị trí địa lý thuận lợi, nơi đây còn có tiềm năng
> phát triển du
>
> **hà nội là thủ đô của** nước cộng hòa xã hội chủ nghĩa việt nam, là thành phố trực thuộc trung ương do nhà nước đại cồ việt quản
> lý. theo hiến pháp
>
> **việt nam là một quốc gia** có nền kinh tế phát triển, thu nhập bình quân đầu người cao. tuy nhiên, do ảnh hưởng của dịch covid
> 19 nên nhiều doanh

The text is fluent but the facts are not reliable, as expected from a small base model.

### Reproduce

| Step | Script | Notebook |
|---|---|---|
| Tokenizer | `python scripts/build_tokenizer.py --out tokenizer` | `01_tokenizer.ipynb` |
| Data (500M tokens) | `python scripts/prepare_data.py --out data` | `02_data.ipynb` |
| Pretraining | `python scripts/pretrain.py --data data --out runs` | `03_model_and_pretraining.ipynb` |
| Text generation | `python scripts/generate.py --checkpoint runs/final "hà nội là"` | `04_inference.ipynb` |
| Export to Hugging Face | `python scripts/export_hf.py --checkpoint runs/final --out hf_export` | |
| Evaluation | `python scripts/evaluate_lm.py --checkpoint runs/final --val data/val.txt` | `05_evaluation_and_finetuning.ipynb` |
| Fine-tuning | `python scripts/finetune_vsfc.py --model ours --out results/vsfc_ours.json` | `05_evaluation_and_finetuning.ipynb` |

`python scripts/pretrain.py --tiny` runs the whole loop with a small model on CPU, to check the setup. The notebooks are the
original Colab runs, with their outputs.

Tests (CPU, about 30 seconds):

```bash
python -m pytest
```

## Repository

```
qwen_vi/
  model.py       the transformer: attention with KV cache, RoPE, RMSNorm, SwiGLU; checkpoint save and load
  hf.py          conversion to and from transformers.Qwen2ForCausalLM, loading from the Hub
  tokenizer.py   BPE training and loading
  text.py        cleaning of Wikipedia and web text
  data.py        CulturaX sampling, packing into 512-token blocks
  pretrain.py    training loop: AdamW, warm-up + cosine schedule, gradient accumulation, evaluation, checkpoints
  generate.py    sampling: temperature, top-k, top-p, repetition penalty
  evaluate.py    bits per character, perplexity, repetition and variety of generated text
  finetune.py    UIT-VSFC loading, classifier head, fine-tuning loop, macro-F1
scripts/         command-line entry points for each step
results/         the measured evaluation and fine-tuning results (JSON)
notebooks/       the Colab notebooks of the original run, and the evaluation notebook
tests/           model, conversion, cleaning, evaluation and fine-tuning tests
```

## Limits

- Lower-case text without symbols only, as in the pretraining data.
- 500 million tokens is little for 0.5B parameters (about 1 token per parameter); facts and long-range coherence are weak.
- Greedy decoding repeats itself (half of its 4-grams on held-out prompts): use sampling.
- Base model, no instruction tuning or safety filtering of its outputs.
