import os
import json
import time
import subprocess
import sys
from pathlib import Path
from langchain_ollama import ChatOllama

ROOT = Path(__file__).resolve().parents[2] / "week4" / "workload"
MODEL = os.getenv("MODEL", "llama3.2:3b")
RUN_ID = os.getenv("RUN_ID", "1")
MODEL_TAG = MODEL.replace(":", "_").replace("/", "_")

def list_files():
    return [
        str(p.relative_to(ROOT))
        for p in ROOT.rglob("*")
        if p.is_file()
    ]

def read_file(path):
    target = ROOT / path
    return target.read_text(errors="replace")

def run_tests():
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=60,
    )
    return result.stdout

# --------------------------------------------------
# CONTROLLED V2 TIMING
# Baseline has no provenance layer.
# --------------------------------------------------

setup_start = time.perf_counter()

setup_end = time.perf_counter()
setup_sec = setup_end - setup_start

workload_start = time.perf_counter()

print("\n===== BASELINE WORKLOAD =====")

print("\n1. LIST FILES")
files = list_files()
print("\n".join(files))

print("\n2. READ SOURCE FILE")
source = read_file("sample_project.py")
print(source)

print("\n3. READ README")
readme = read_file("README.md")
print(readme)

print("\n4. RUN TESTS")
test_result = run_tests()
print(test_result)

llm = ChatOllama(
    model=MODEL,
    temperature=0,
)

prompt = f"""
You analyzed a small Python project.

SOURCE:
{source}

README:
{readme}

TEST RESULT:
{test_result}

Give a concise final answer containing:

1. What calculate_final_price does.
2. The expected final price for price=100, quantity=3,
   discount=10 percent.
3. Whether the tests passed.

Do not request any additional tools.
"""

print("\n===== FINAL LLM ANALYSIS =====")

response = llm.invoke(prompt)
final_answer = response.content.strip()

print(final_answer)

workload_end = time.perf_counter()

workload_sec = workload_end - workload_start

# Baseline has no provenance finalization.
finalization_start = time.perf_counter()
finalization_end = time.perf_counter()

provenance_finalization_sec = (
    finalization_end - finalization_start
)

end_to_end_sec = finalization_end - setup_start

output = {
    "system": "baseline",
    "model": MODEL,
    "run_id": RUN_ID,
    "timing_version": "controlled_v2",
    "runtime_sec": end_to_end_sec,
    "setup_sec": setup_sec,
    "workload_sec": workload_sec,
    "provenance_finalization_sec": provenance_finalization_sec,
    "end_to_end_sec": end_to_end_sec,
    "llm_calls": 1,
    "tool_calls": 4,
    "timing_boundary": (
        "setup + workload + baseline finalization"
    ),
    "workload": [
        "list_files",
        "read_file:sample_project.py",
        "read_file:README.md",
        "run_command:pytest",
    ],
    "test_result": test_result.strip(),
    "final_answer": final_answer,
}

output_file = (
    Path(__file__).resolve().parents[1]
    / "results"
    / f"baseline_{MODEL_TAG}_run{RUN_ID}.json"
)

output_file.parent.mkdir(parents=True, exist_ok=True)
output_file.write_text(json.dumps(output, indent=2))

print("\n==============================")
print("BASELINE EXPERIMENT COMPLETE")
print("==============================")
print(f"Setup: {setup_sec:.6f} seconds")
print(f"Workload: {workload_sec:.6f} seconds")
print(
    f"Provenance finalization: "
    f"{provenance_finalization_sec:.6f} seconds"
)
print(f"End-to-end: {end_to_end_sec:.6f} seconds")
print("LLM calls: 1")
print("Tool calls: 4")
print(f"Saved results to: {output_file}")
