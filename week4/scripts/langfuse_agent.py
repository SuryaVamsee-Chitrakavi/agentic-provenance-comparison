import os
import json
import subprocess
import sys
import time
from pathlib import Path

from langfuse import get_client, observe
from langchain_ollama import ChatOllama

ROOT = Path(__file__).resolve().parents[2] / "week4" / "workload"
MODEL = os.getenv("MODEL", "llama3.2:3b")
RUN_ID = os.getenv("RUN_ID", "1")
MODEL_TAG = MODEL.replace(":", "_").replace("/", "_")


@observe(name="list_files")
def list_files():
    files = [
        str(p.relative_to(ROOT))
        for p in ROOT.glob("*")
        if p.is_file()
    ]
    return "\n".join(files)


@observe(name="read_file")
def read_file(path):
    target = ROOT / path
    return target.read_text(errors="replace")


@observe(name="run_tests")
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


@observe(name="llm_analysis")
def llm_analysis(source, readme, test_result):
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
2. The expected final price for price=100, quantity=3, discount=10 percent.
3. Whether the tests passed.

Do not request any additional tools.
"""

    response = llm.invoke(prompt)
    return response.content.strip()


@observe(name="langfuse_agent_run")
def main():
    print("=" * 40)
    print("LANGFUSE EXPERIMENT")
    print("=" * 40)

    # --------------------------------------------------
    # CONTROLLED TIMING
    # --------------------------------------------------

    setup_start = time.perf_counter()

    setup_end = time.perf_counter()
    setup_sec = setup_end - setup_start

    workload_start = time.perf_counter()

    print("\n1. LIST FILES")
    files_result = list_files()
    print(files_result)

    print("\n2. READ SOURCE FILE")
    source = read_file("sample_project.py")
    print(source)

    print("\n3. READ README")
    readme = read_file("README.md")
    print(readme)

    print("\n4. RUN TESTS")
    test_result = run_tests()
    print(test_result)

    print("\n5. LLM ANALYSIS")
    final_answer = llm_analysis(
        source,
        readme,
        test_result
    )
    print(final_answer)

    workload_end = time.perf_counter()

    workload_sec = workload_end - workload_start

    # --------------------------------------------------
    # LANGFUSE FINALIZATION
    # This MUST be included in the end-to-end timing.
    # --------------------------------------------------

    finalization_start = time.perf_counter()

    get_client().flush()

    finalization_end = time.perf_counter()

    provenance_finalization_sec = (
        finalization_end - finalization_start
    )

    end_to_end_sec = finalization_end - setup_start

    print("\n" + "=" * 40)
    print("LANGFUSE EXPERIMENT COMPLETE")
    print("=" * 40)
    print(f"Setup: {setup_sec:.6f} seconds")
    print(f"Workload: {workload_sec:.6f} seconds")
    print(
        f"Provenance finalization: "
        f"{provenance_finalization_sec:.6f} seconds"
    )
    print(f"End-to-end: {end_to_end_sec:.6f} seconds")
    print("LLM calls: 1")
    print("Tool calls: 4")

    output = {
        "system": "langfuse",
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
            "setup + workload + Langfuse finalization"
        ),
        "trajectory": [
            "list_files",
            "read_file:sample_project.py",
            "read_file:README.md",
            "run_command:pytest",
            "llm_analysis",
        ],
        "final_answer": final_answer,
    }

    output_file = (
        Path(__file__).resolve().parents[1]
        / "results"
        / f"langfuse_{MODEL_TAG}_run{RUN_ID}.json"
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(output, indent=2))

    print(f"Saved local result to: {output_file}")

if __name__ == "__main__":
    main()
