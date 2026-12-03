import json
import subprocess
from pathlib import Path

from datasets import load_dataset

INSTANCE_ID = "sympy__sympy-20590"

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT / "workspace"
TASK_DIR = WORKSPACE / INSTANCE_ID

print("Loading SWE-bench Lite...")

dataset = load_dataset(
    "SWE-bench/SWE-bench_Lite",
    split="test"
)

task = None

for row in dataset:
    if row["instance_id"] == INSTANCE_ID:
        task = row
        break

if task is None:
    raise RuntimeError(f"Could not find {INSTANCE_ID}")

print("\nTask found!")
print("Instance:", task["instance_id"])
print("Repository:", task["repo"])
print("Base commit:", task["base_commit"])

WORKSPACE.mkdir(exist_ok=True)

metadata_file = WORKSPACE / f"{INSTANCE_ID}_metadata.json"
metadata_file.write_text(
    json.dumps(dict(task), indent=2)
)

problem_file = WORKSPACE / f"{INSTANCE_ID}_problem.txt"
problem_file.write_text(task["problem_statement"])

if not TASK_DIR.exists():
    repo_url = f"https://github.com/{task['repo']}.git"

    print("\nCloning repository...")
    print(repo_url)

    subprocess.run(
        [
            "git",
            "clone",
            repo_url,
            str(TASK_DIR),
        ],
        check=True,
    )

print("\nChecking out benchmark base commit...")

subprocess.run(
    [
        "git",
        "checkout",
        task["base_commit"]
    ],
    cwd=TASK_DIR,
    check=True,
)

print("\nSETUP COMPLETE")
print("Repository:", TASK_DIR)
print("Problem statement:", problem_file)
