import json, urllib.request
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) microduck-check/1.0"}
def get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))
d = get("https://microduck.20231114.xyz/api/catalogue?ours=1")
print("ours:", d["count"], " total:", d["catalogue_total"])
for p in d["policies"]:
    print(f"  {p['repo']:<52} {p['servos']:<8} variants={[v.get('name') for v in p.get('variants', [])]}")
