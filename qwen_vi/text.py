"""Text cleaning: one function for the tokenizer corpus (Vietnamese Wikipedia), one for the pretraining corpus (CulturaX)."""
import re
import unicodedata

VIETNAMESE_LETTER = re.compile(
    r'[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ'
    r'ÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ]')

# Tokenizer corpus (Wikipedia): keeps case and punctuation.
_WIKI_TEMPLATE = re.compile(r'<templatestyles[^>]*/>', re.I)
_WIKI_DIRECTIVE = re.compile(r'__[A-Z]+__')
_HTML_ENTITY = re.compile(r'&(?:lt|gt|amp|quot|nbsp|apos|#\d+|#x[0-9a-fA-F]+);')
_HTML_ENTITIES = {'&lt;': '<', '&gt;': '>', '&amp;': '&', '&quot;': '"', '&nbsp;': ' ', '&apos;': "'"}
_HTML_TAG = re.compile(r'<[^>]+>')
_URL = re.compile(r'https?://\S+|www\.\S+')
_EMAIL = re.compile(r'\S+@\S+\.\S+')
_CONTROL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')
_SPACES = re.compile(r'[ \t]+')
_NEWLINES = re.compile(r'\n{3,}')
_PUNCTUATION = [('\u201c', '"'), ('\u201d', '"'), ('\u2018', "'"), ('\u2019', "'"), ('\u2013', '-'), ('\u2014', '-'),
                ('\u2026', '...'), ('\u00a0', ' ')]


def clean_wiki(text: str, min_line_chars: int = 30) -> str:
  """NFC, no wiki markup, HTML, URL or e-mail; lines shorter than min_line_chars or without a Vietnamese letter are dropped."""
  text = unicodedata.normalize('NFC', text)
  text = _WIKI_DIRECTIVE.sub('', _WIKI_TEMPLATE.sub('', text))
  text = _HTML_TAG.sub(' ', _HTML_ENTITY.sub(lambda m: _HTML_ENTITIES.get(m.group(0), ''), text))
  text = _EMAIL.sub('', _URL.sub('', text))
  for source, target in _PUNCTUATION:
    text = text.replace(source, target)
  text = _CONTROL.sub('', text)
  lines = [_SPACES.sub(' ', line).strip() for line in text.splitlines()]
  text = '\n'.join(line for line in lines if len(line) >= min_line_chars and VIETNAMESE_LETTER.search(line))
  return _NEWLINES.sub('\n\n', text).strip()


# Pretraining corpus (CulturaX): one document per line, lower case, most symbols removed.
_WEB_URL = re.compile(r'(https?://\S+|www\.\S+|\b[\w\-]+\.(?:com|net|vn|org|info|biz)\S*)', re.I)
_ADVERTISING = re.compile(r'(Xem Nơi Bán|Mua ngay tại|Hotline\s*[:.]?\s*0\d{8,10}|Liên hệ\s*[:.]?\s*0\d{8,10})', re.I)
_REPEATED_CHAR = re.compile(r'([^\d\s])\1{4,}')
_SYMBOLS = re.compile(r'[\*\"“”\n\\…\+\-\/=\(\)‘•:\[\]\|’;]')
_PUNCTUATION_RUN = re.compile(r'([!,?])\1+')
MIN_DOCUMENT_CHARS = 50


def clean_web(text: str) -> str:
  """The cleaning of the pretraining data: the model only ever saw text in this form, so prompts and evaluation text go through it too."""
  if not text or len(text) < MIN_DOCUMENT_CHARS:
    return ''
  text = unicodedata.normalize('NFC', text)
  if '\ufffd' in text:
    return ''
  text = _SYMBOLS.sub(' ', _WEB_URL.sub(' ', _HTML_TAG.sub(' ', text)))
  text = _PUNCTUATION_RUN.sub(r'\1', ' '.join(text.split()))
  return _REPEATED_CHAR.sub(r'\1\1', text).lower().strip()


def is_advertising(text: str) -> bool:
  """Too short, or at least two shop phrases ("Mua ngay tại", "Hotline 09...")."""
  return len(text) < MIN_DOCUMENT_CHARS or len(_ADVERTISING.findall(text)) >= 2


def normalize_prompt(text: str) -> str:
  """NFC and single spaces, lower case like the training data."""
  return ' '.join(unicodedata.normalize('NFC', text).split()).lower()
