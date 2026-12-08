@echo off
REM Runs the flamingo v2 finish pipeline (measure -> gate -> compare with v1 ->
REM publish) from a scheduled task, so it is not in this session's process tree.
REM The wrapper writes its own log; this only catches what escapes it.
"D:\duck\repos\microduck_rl\.venv\Scripts\python.exe" "D:\duck\setup\run_flamingo_v2_finish.py" >> "D:\duck\logs\night\finish_flamingo_v2_schtask.log" 2>&1
