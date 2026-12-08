"""Compare the publish plan's install class with what the published XL330 manifests say.

The plan is generated from the task list; the published manifests are what the
daemon actually reads. If they disagree, one of them is wrong -- and the
publisher refuses to publish a manifest whose class contradicts the run.
"""
import json
import urllib.request
from pathlib import Path

plan = json.loads(Path(r"D:\duck\share\night_publish_plan.json").read_text(encoding="utf-8"))

rows = []
for item in plan:
    repo = item.get("xl330_repo")
    if not repo:
        rows.append((item["task_id"], item.get("class"), None, None, "no xl330 repo"))
        continue
    url = f"https://huggingface.co/youttiao/{repo}/raw/main/manifest.json"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "microduck-check/1.0"})
        manifest = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        rows.append((item["task_id"], item.get("class"), None, None, f"fetch failed: {exc}"))
        continue
    published = (manifest.get("eval") or {}).get("install_class")
    kind = manifest.get("kind")
    encoding = (manifest.get("command") or {}).get("encoding")
    name = manifest.get("name")
    rows.append((item["task_id"], item.get("class"), published, f"kind={kind} enc={encoding}", f"name={name}"))

print(f"{'task':<52} {'plan':<5} {'published':<9} notes")
mismatch = 0
missing = 0
for task, plan_class, published, notes, extra in rows:
    flag = ""
    if published is None:
        flag = "  <-- 没有已发布的 XL330 manifest"
        missing += 1
    elif str(plan_class).upper() != str(published).upper():
        flag = "  <-- 不一致"
        mismatch += 1
    print(f"{task:<52} {str(plan_class):<5} {str(published):<9} {notes} {extra}{flag}")
print()
print("不一致:", mismatch, " 缺已发布 manifest:", missing, " 共:", len(rows))
