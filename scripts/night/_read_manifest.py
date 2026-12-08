import json, urllib.request
from pathlib import Path
tok = Path.home()/".cache"/"huggingface"/"token"
token = tok.read_text(encoding="utf-8").strip() if tok.is_file() else ""
def get(url):
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()
repo = "youttiao/microduck-expressive-cmu43t01walk-hd1910"
files = json.loads(get(f"https://huggingface.co/api/models/{repo}")).get("siblings", [])
print("files:", [f.get("rfilename") for f in files])
print("private:", json.loads(get(f"https://huggingface.co/api/models/{repo}")).get("private"))
manifest = json.loads(get(f"https://huggingface.co/{repo}/resolve/main/manifest.json").decode("utf-8"))
print(json.dumps(manifest, ensure_ascii=False, indent=2))
