"""Check the live site: does the servo filter and the JSON twin agree?"""
import json
import re
import urllib.request

BASE = "https://microduck.20231114.xyz"


def get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "microduck-check/1.0"})
    return urllib.request.urlopen(req, timeout=30).read().decode("utf-8")


html = get(f"{BASE}/?servo=hd1910")
print("舵机筛选行在页面上:", bool(re.search(r'filters__label">舵机', html)))
for m in re.finditer(r'<a class="pill" href="([^"]*servo=[^"]*)"[^>]*>(.*?)</a>', html, re.S):
    label = re.sub(r"<[^>]+>", " ", m.group(2))
    print("   ", m.group(1), "|", " ".join(label.split()))

api = json.loads(get(f"{BASE}/api/catalogue?servo=hd1910&limit=0"))
print("JSON total(hd1910) =", api["total"], " filters =", api["filters"])
print("每一条都是 hd1910:", all(p["servos"] == "hd1910" for p in api["policies"]))
if api["policies"]:
    p = api["policies"][0]
    print("样例:", p["repo"], "| servos =", p["servos"], "| variants =", p["variants"])

full = json.loads(get(f"{BASE}/api/catalogue?limit=0"))
ours = [p for p in full["policies"] if p["repo"] == "youttiao/microduck-flamingo-cycle"]
if ours:
    p = ours[0]
    print("已发布的 xl330 flamingo:", p["slug"], "| servos =", p["servos"], "| variants =", p["variants"])

page = get(f"{BASE}/?servo=hd1910")
m = re.search(r"<h2>策略目录</h2>.*?(\d+)\s*条（共", page, re.S)
print("页面说的条数:", m.group(1) if m else "?", " JSON 说的:", api["total"])
