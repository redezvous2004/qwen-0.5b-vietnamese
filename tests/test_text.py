from qwen_vi.text import clean_web, clean_wiki, is_advertising, normalize_prompt


def test_clean_wiki_keeps_vietnamese_lines_only():
  text = '<templatestyles src="x.css" />__NOEDITSECTION__\nTiếng Việt, cũng gọi là tiếng Việt Nam, là ngôn ngữ của người Việt.\nAB'
  assert clean_wiki(text) == 'Tiếng Việt, cũng gọi là tiếng Việt Nam, là ngôn ngữ của người Việt.'
  assert clean_wiki('Xem thêm tại https://www.example.com hoặc email test@example.com nhé các bạn.') == 'Xem thêm tại hoặc email nhé các bạn.'


def test_clean_web_lowercases_and_removes_symbols():
  raw = 'Hà Nội (thủ đô) có nhiều \"di tích\" lịch sử!!! Xem www.example.vn/abc — rất đẹppppp và đáng đến thăm.'
  assert clean_web(raw) == 'hà nội thủ đô có nhiều di tích lịch sử! xem — rất đẹpp và đáng đến thăm.'
  assert clean_web('quá ngắn') == ''
  assert clean_web('văn bản có ký tự lỗi \ufffd ở giữa nên bị bỏ hẳn đi khỏi dữ liệu huấn luyện') == ''


def test_advertising_filter():
  ad = 'mua ngay tại cửa hàng, hotline 0912345678, liên hệ 0987654321 để được tư vấn miễn phí ngay hôm nay'
  assert is_advertising(ad)
  assert not is_advertising('một đoạn văn bình thường về lịch sử việt nam, không có quảng cáo nào ở đây cả')


def test_normalize_prompt():
  assert normalize_prompt('  Hà   Nội\tlà ') == 'hà nội là'
