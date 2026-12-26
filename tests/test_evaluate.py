import math

import torch

from qwen_vi.evaluate import distinct, language_model_scores, negative_log_likelihood, repetition, token_stream


class Uniform(torch.nn.Module):
  """Gives every token of the vocabulary the same probability."""

  def __init__(self, vocab):
    super().__init__()
    self.vocab = vocab
    self.dummy = torch.nn.Parameter(torch.zeros(1))

  def forward(self, tokens):
    return torch.zeros(*tokens.shape, self.vocab) + self.dummy, None


def test_every_token_after_the_first_is_predicted_once():
  ids = list(range(5, 5 + 1000))
  for window in (2, 7, 512, 2000):
    nats, count = negative_log_likelihood(Uniform(1100), ids, window=window, batch_size=3)
    assert count == len(ids) - 1
    assert math.isclose(nats, count * math.log(1100), rel_tol=1e-5)


def test_bits_per_character_of_a_uniform_model(char_tokenizer):
  texts = ['xin chào', 'việt nam']
  ids, characters = token_stream(char_tokenizer, texts, 3)
  assert len(ids) == characters == 18
  scores = language_model_scores(Uniform(100), char_tokenizer, texts, 3)
  assert math.isclose(scores['bits_per_character'], 17 * math.log2(100) / 18, rel_tol=1e-3)
  assert math.isclose(scores['perplexity_per_token'], 100, rel_tol=1e-3)


def test_repetition_and_distinct():
  assert repetition('một hai ba bốn năm sáu') == 0
  assert repetition('a b c d a b c d a b c d') > 0.5
  assert distinct(['a b c', 'a b c']) == 0.5
