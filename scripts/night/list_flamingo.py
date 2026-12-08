import sys, torch
sys.path.insert(0, r"D:\duck\repos\microduck_rl\src")
from mjlab.tasks.registry import list_tasks, load_env_cfg
tasks = [t for t in list_tasks() if "Flamingo" in t]
print("flamingo tasks:")
for t in tasks: print("  ", t)
