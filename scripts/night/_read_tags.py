import json, urllib.request
from pathlib import Path
tok = Path.home()/".cache"/"huggingface"/"token"
token = tok.read_text(encoding="utf-8").strip() if tok.is_file() else ""
def get(url):
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))
for repo in ("youttiao/microduck-expressive-cmu43t01walk-hd1910",
             "youttiao/microduck-expressive-cmu43t01walk"):
    d = get(f"https://huggingface.co/api/models/{repo}")
    print(repo)
    print("   tags:", d.get("tags"))
    print("   private:", d.get("private"), " files:", [f.get("rfilename") for f in d.get("siblings", [])])
