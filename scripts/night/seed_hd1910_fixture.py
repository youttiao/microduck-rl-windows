"""Put a local HD-1910 twin of the published flamingo-cycle into the cache.

Only for looking at the site: the real HD-1910 policy is still training. The
manifest here is the one the publisher actually builds (dry-run, 2026-12-08),
so what the site does with it is what it will do with the real thing.

The owner has to match the real one's (`youttiao`), because a family is the same
owner's policy trained against another servo -- that is the rule the site uses.

    python seed_hd1910_fixture.py          # seed
    python seed_hd1910_fixture.py --clear  # remove it again
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"D:\duck\repos\microduck-platform")

from app import catalog, db

REPO = "youttiao/microduck-flamingo-cycle-hd1910"

#: The manifest the publisher wrote in the dry run, verbatim.
DRY_RUN = Path(r"D:\duck\repos\microduck_rl\publish-flamingo-cycle-hard-hd1910\manifest.json")


def manifest() -> dict:
    if DRY_RUN.is_file():
        return json.loads(DRY_RUN.read_text(encoding="utf-8"))
    raise SystemExit(f"no dry-run manifest at {DRY_RUN}")


if __name__ == "__main__":
    if "--clear" in sys.argv:
        with db.db() as conn:
            conn.execute("DELETE FROM catalog_cache WHERE repo_id = ?", (REPO,))
        catalog.invalidate_cache()
        print("cleared")
    else:
        db.init_db()
        db.cache_put(
            REPO,
            manifest(),
            {
                "files": [],
                "tags": ["microduck"],
                "front_matter_tags": [],
                "slot_hint": None,
                "kind": "model",
                "preview": None,
                "sha": "local-fixture-hd1910",
                "fp": "local-fixture-hd1910",
            },
        )
        catalog.invalidate_cache()
        print("seeded", REPO)
