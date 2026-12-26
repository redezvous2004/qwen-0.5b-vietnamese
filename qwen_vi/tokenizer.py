"""Byte-level BPE tokenizer trained on Vietnamese Wikipedia (published as KienCAS/vietnamese-bpe-32k)."""
SPECIAL_TOKENS = ['[UNK]', '[PAD]', '[BOS]', '[EOS]', '[MASK]']  # ids 0 to 4
HUB_TOKENIZER = 'KienCAS/vietnamese-bpe-32k'


def train_bpe(corpus_files, save_path, vocab_size=32000, min_frequency=3):
  """Byte-level, so any text can be encoded (no unknown token in practice). NFC normalisation, because Vietnamese letters with two
  diacritics exist both as one code point and as a letter followed by combining marks."""
  from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
  tokenizer = Tokenizer(models.BPE(unk_token='[UNK]'))
  tokenizer.normalizer = normalizers.NFC()
  tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
  tokenizer.decoder = decoders.ByteLevel()
  trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=SPECIAL_TOKENS,
                                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
  tokenizer.train([str(f) for f in corpus_files], trainer)
  bos, eos = tokenizer.token_to_id('[BOS]'), tokenizer.token_to_id('[EOS]')
  tokenizer.post_processor = processors.TemplateProcessing(
      single='[BOS] $A [EOS]', pair='[BOS] $A [EOS] [BOS] $B [EOS]', special_tokens=[('[BOS]', bos), ('[EOS]', eos)])
  tokenizer.save(str(save_path))
  return tokenizer


def wrap(tokenizer_file, model_max_length=2048):
  """transformers.PreTrainedTokenizerFast around a tokenizer.json, with the special tokens named."""
  from transformers import PreTrainedTokenizerFast
  return PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_file), bos_token='[BOS]', eos_token='[EOS]', unk_token='[UNK]',
                                 pad_token='[PAD]', mask_token='[MASK]', model_max_length=model_max_length)


def fertility(tokenizer, texts) -> float:
  """Tokens per word: lower means the tokenizer cuts the language into fewer pieces."""
  words = sum(len(t.split()) for t in texts)
  tokens = sum(len(tokenizer.encode(t, add_special_tokens=False)) for t in texts)
  return tokens / max(words, 1)
