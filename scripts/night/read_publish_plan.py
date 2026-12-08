"""Read the night publish plan: what the XL330<->HD1910 pairing says about names."""
import json
from pathlib import Path

plan = json.loads(Path(r"D:\duck\share\night_publish_plan.json").read_text(encoding="utf-8"))
print("top-level type:", type(plan).__name__)
if isinstance(plan, dict):
    print("keys:", list(plan.keys())[:10])
    items = plan.get("families") or plan.get("jobs") or plan.get("pairs") or []
else:
    items = plan
if isinstance(items, dict):
    items = list(items.values())
print("entries:", len(items))
print("--- first entry ---")
print(json.dumps(items[0], ensure_ascii=False, indent=2)[:1200])
print("--- flamingo entries ---")
for item in items:
    blob = json.dumps(item, ensure_ascii=False)
    if "flamingo" in blob.lower():
        print(json.dumps(item, ensure_ascii=False, indent=2))
