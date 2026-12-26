import torch

from qwen_vi.finetune import SequenceClassifier, batches, finetune, macro_f1
from qwen_vi.model import Model


def test_padding_does_not_change_the_prediction(tiny):
  classifier = SequenceClassifier(Model(tiny), 3).eval()
  tokens = torch.tensor([[5, 6, 7, 1, 1, 1]])
  with torch.no_grad():
    padded = classifier(tokens, torch.tensor([3]))
    alone = classifier(tokens[:, :3], torch.tensor([3]))
  assert torch.allclose(padded, alone, atol=1e-5)


def test_batches_pad_on_the_right():
  tokens, lengths, labels = next(batches([[5, 6, 7], [8]], [2, 0], 2, pad_id=1))
  assert tokens.tolist() == [[5, 6, 7], [8, 1, 1]] and lengths.tolist() == [3, 1] and labels.tolist() == [2, 0]


def test_macro_f1():
  assert macro_f1([0, 1, 2], [0, 1, 2], 3) == 1
  assert abs(macro_f1([0, 0, 1, 1], [0, 0, 0, 0], 2) - (2 / 3) / 2) < 1e-9


def test_learns_an_easy_task(tiny, char_tokenizer):
  # label = which of three letters the sentence starts with
  sentences = [f'{c} câu số {i}' for i in range(60) for c in 'abc']
  labels = [i % 3 for i in range(len(sentences))]
  data = {'train': (sentences, labels), 'dev': (sentences[:30], labels[:30]), 'test': (sentences[30:60], labels[30:60])}
  result = finetune(Model(tiny), char_tokenizer, data, pad_id=1, epochs=8, lr=3e-3, batch_size=16, log=lambda _: None)
  assert result['test_accuracy'] > 0.9
