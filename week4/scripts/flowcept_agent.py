import sys
import os
import json
import time
import subprocess
from pathlib import Path

from langchain_ollama import ChatOllama
from flowcept import Flowcept, FlowceptTask
from flowcept.commons.vocabulary import PROV_AGENT


ROOT = Path(__file__).resolve().parents[2] / "week4" / "workload"
MODEL = os.getenv("MODEL", "llama3.2:3b")
RUN_ID = os.getenv("RUN_ID", "1")
MODEL_TAG = MODEL.replace(":", "_").replace("/", "_")
AGENT_ID = "week4-flowcept-agent"


def record_tool(name, inputs, func):
    with FlowceptTask(
        activity_id=name,
        used=inputs,
        agent_id=AGENT_ID,
        subtype=PROV_AGENT.AGENT_TOOL,
        capture_telemetry=False,
    ) as task:
        try:
            result = func()
        except Exception as e:
            result = f"ERROR: {type(e).__name__}: {e}"

        task.end(generated={"result": result})

    return result


def list_files():
    def action():
        files = [
            str(p.relative_to(ROOT))
            for p in ROOT.rglob("*")
            if p.is_file()
        ]
        return "\n".join(files)

    return record_tool(
        "list_files",
        {"path": "."},
        action,
    )


def read_file(path):
    def action():
        target = ROOT / path

        if not target.exists():
            return f"ERROR: file does not exist: {path}"

        return target.read_text(errors="replace")

    return record_tool(
        "read_file",
        {"path": path},
        action,
    )


def run_tests():
    def action():
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
        )

        return result.stdout

    return record_tool(
        "run_command",
        {"command": "python -m pytest -q"},
        action,
    )


print("\n================================")
print("FLOWCEPT / PROV-AGENT EXPERIMENT")
print("================================")

# --------------------------------------------------
# CONTROLLED TIMING
# --------------------------------------------------

setup_start = time.perf_counter()

# Start FlowCept recording
flowcept = Flowcept()
flowcept.start()

setup_end = time.perf_counter()
setup_sec = setup_end - setup_start

workload_start = time.perf_counter()

print("\n1. LIST FILES")
files = list_files()
print(files)

print("\n2. READ SOURCE FILE")
source = read_file("sample_project.py")
print(source)

print("\n3. READ README")
readme = read_file("README.md")
print(readme)

print("\n4. RUN TESTS")
test_result = run_tests()
print(test_result)

# --------------------------------------------------
# QWEN FINAL ANALYSIS
# --------------------------------------------------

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

print("\n===== FINAL QWEN ANALYSIS =====")

with FlowceptTask(
    activity_id="llm_interaction",
    used={"prompt": prompt},
    agent_id=AGENT_ID,
    subtype=PROV_AGENT.AI_MODEL_INVOCATION,
    capture_telemetry=False,
) as task:

    response = llm.invoke(prompt)
    final_answer = response.content.strip()

    task.end(
        generated={
            "response": final_answer
        }
    )

print(final_answer)

workload_end = time.perf_counter()

workload_sec = workload_end - workload_start

# --------------------------------------------------
# FLOWCEPT FINALIZATION
# This MUST be inside the measured end-to-end path.
# --------------------------------------------------

finalization_start = time.perf_counter()

flowcept.stop()

finalization_end = time.perf_counter()

provenance_finalization_sec = (
    finalization_end - finalization_start
)

end_to_end_sec = finalization_end - setup_start

print("\n================================")
print("FLOWCEPT EXPERIMENT COMPLETE")
print("================================")
print(f"Setup: {setup_sec:.6f} seconds")
print(f"Workload: {workload_sec:.6f} seconds")
print(
    f"Provenance finalization: "
    f"{provenance_finalization_sec:.6f} seconds"
)
print(f"End-to-end: {end_to_end_sec:.6f} seconds")

print("\nFlowCept recording stopped.")

# --------------------------------------------------
# SAVE BASIC EXPERIMENT RESULT
# --------------------------------------------------

output = {
    "system": "flowcept_prov_agent",
    "model": MODEL,
    "timing_version": "controlled_v2",
    "runtime_sec": end_to_end_sec,
    "setup_sec": setup_sec,
    "workload_sec": workload_sec,
    "provenance_finalization_sec": provenance_finalization_sec,
    "end_to_end_sec": end_to_end_sec,
    "llm_calls": 1,
    "tool_calls": 4,
    "timing_boundary": (
        "setup + workload + FlowCept finalization"
    ),
    "test_result": test_result.strip(),
    "final_answer": final_answer,
}

output_file = (
    Path(__file__).resolve().parents[1]
    / "results"
    / f"flowcept_{MODEL_TAG}_run{RUN_ID}.json"
)

output_file.parent.mkdir(parents=True, exist_ok=True)
output_file.write_text(json.dumps(output, indent=2))

print(f"Saved experiment result to: {output_file}")
