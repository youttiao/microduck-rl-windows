import json, urllib.request
from pathlib import Path
tok = Path.home()/".cache"/"huggingface"/"token"
token = tok.read_text(encoding="utf-8").strip() if tok.is_file() else ""
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "microduck-check/1.0"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))
items = get("https://huggingface.co/api/models?author=youttiao&full=true&limit=100")
ids = sorted(i["id"] for i in items)
print(f"{len(ids)} repos under youttiao:")
for i in ids:
    print("  ", i)
print()
print("cmu43t01walk-hd1910 in the listing:", "youttiao/microduck-expressive-cmu43t01walk-hd1910" in ids)
