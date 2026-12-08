"""Record the 3D replays the website is missing for our new HD-1910 policies.

`publish_replays.py --from-site` asks the live site which policies are ours,
writes that list to the committed target file, records only what has no replay
yet, verifies everything on disk and prints what changed in the website's
repository. It never pushes: pushing the website's `main` deploys the site.

The HF token is read from the local cache into the environment — never printed,
never on a command line.
"""
import os
import pathlib
import subprocess
import sys

SIM = pathlib.Path(r"D:\duck\repos\microduck-sim")
PYTHON = SIM / ".venv" / "Scripts" / "python.exe"
LOG = pathlib.Path(r"D:\duck\logs\night\replay_publish.log")

token = pathlib.Path(os.path.expanduser(r"~\.cache\huggingface\token"))
if token.is_file():
    os.environ["HF_TOKEN"] = token.read_text(encoding="utf-8").strip()
    print("HF_TOKEN set from the local cache (value not printed)")
else:
    print("warning: no HF token in the local cache — the Hub will rate-limit by IP")

LOG.parent.mkdir(parents=True, exist_ok=True)
argv = [str(PYTHON), str(SIM / "tools" / "publish_replays.py"),
        "--from-site", "https://microduck.20231114.xyz"]
with LOG.open("a", encoding="utf-8", errors="replace") as fh:
    fh.write("\n==== replay publish start ====\n")
    fh.write(" ".join(argv) + "\n")
    fh.flush()
    proc = subprocess.run(argv, cwd=str(SIM), stdout=fh, stderr=subprocess.STDOUT)
    fh.write(f"==== replay publish exit {proc.returncode} ====\n")
print("replay publish exit", proc.returncode, "->", LOG)
sys.exit(proc.returncode)
