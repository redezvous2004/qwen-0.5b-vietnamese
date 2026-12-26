import pytest

from qwen_vi.tokenizer import SPECIAL_TOKENS, fertility, train_bpe

pytest.importorskip('tokenizers')


def test_train_bpe(tmp_path):
  corpus = tmp_path / 'corpus.txt'
  corpus.write_text('\n'.join(['tiếng việt là ngôn ngữ của người việt', 'hà nội là thủ đô của việt nam'] * 200), encoding='utf-8')
  tokenizer = train_bpe([corpus], tmp_path / 'tokenizer.json', vocab_size=400, min_frequency=2)
  assert [tokenizer.token_to_id(t) for t in SPECIAL_TOKENS] == [0, 1, 2, 3, 4]
  ids = tokenizer.encode('hà nội là thủ đô').ids
  assert ids[0] == 2 and ids[-1] == 3  # [BOS] ... [EOS]
  assert tokenizer.decode(ids) == 'hà nội là thủ đô'
  assert tokenizer.encode('việt nam').tokens != list('việt nam')  # frequent pieces are merged


def test_fertility():
  class Split:
    def encode(self, text, add_special_tokens=False):
      return list(text.replace(' ', ''))
  assert fertility(Split(), ['ab cd']) == 2
