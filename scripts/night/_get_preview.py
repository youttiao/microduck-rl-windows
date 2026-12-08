import urllib.request
from pathlib import Path
tok = Path.home()/".cache"/"huggingface"/"token"
token = tok.read_text(encoding="utf-8").strip() if tok.is_file() else ""
url = "https://huggingface.co/youttiao/microduck-expressive-cmu43t01walk-hd1910/resolve/main/media/preview.mp4"
req = urllib.request.Request(url)
if token:
    req.add_header("Authorization", f"Bearer {token}")
with urllib.request.urlopen(req, timeout=60) as r:
    data = r.read()
out = Path(r"D:\duck\runs\published_cmu43_hd1910_preview.mp4")
out.write_bytes(data)
print("wrote", out, len(data), "bytes")
