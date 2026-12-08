"""Serve the website locally so a page with a 3D replay can be looked at.

The scheduled task starts in the system directory, and uvicorn needs the
repository root to import `app.main`, so the working directory is set here and
the output goes to a log.
"""
import os
import pathlib
import subprocess
import sys

REPO = pathlib.Path(r"D:\duck\repos\microduck-platform")
PYTHON = REPO / ".venv" / "Scripts" / "python.exe"
LOG = pathlib.Path(r"D:\duck\logs\night\local_site.log")

os.chdir(REPO)
LOG.parent.mkdir(parents=True, exist_ok=True)
argv = [str(PYTHON), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
        "--port", "8790"]
with LOG.open("a", encoding="utf-8", errors="replace") as fh:
    fh.write("\n==== local site start ====\n")
    fh.write(" ".join(argv) + "\n")
    fh.flush()
    proc = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT)
print("local site exited", proc.returncode)
sys.exit(proc.returncode)
