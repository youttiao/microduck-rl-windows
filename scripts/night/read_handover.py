"""What the handover tells us to run for each family."""
import json
from pathlib import Path

handover = json.loads(Path(r"D:\duck\share\night_publish_handover.json").read_text(encoding="utf-8"))
print("type:", type(handover).__name__)
items = handover if isinstance(handover, list) else list(handover.values())[0] if isinstance(handover, dict) and handover else []
if isinstance(items, dict):
    items = list(items.values())
print("entries:", len(items))
print("--- first ---")
print(json.dumps(items[0], ensure_ascii=False, indent=2)[:1400])
for item in items:
    blob = json.dumps(item, ensure_ascii=False)
    if "flamingo" in blob.lower() or "cmu43t01walk" in blob.lower():
        print("---")
        print(json.dumps(item, ensure_ascii=False, indent=2))
