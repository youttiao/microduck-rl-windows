@echo off
REM One round of the site's "训练中" panel publisher, from a scheduled task, so
REM the panel keeps updating even when nothing is running in this session.
REM The wrapper writes its own log; this only catches what escapes it.
"D:\duck\repos\microduck_rl\.venv\Scripts\python.exe" "D:\duck\setup\run_flamingo_preview.py" >> "D:\duck\logs\night\dev_preview_schtask.log" 2>&1
