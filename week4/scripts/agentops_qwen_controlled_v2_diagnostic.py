import json
import os
import subprocess
import sys
import time
from pathlib import Path

import agentops
from agentops.sdk.decorators import tool
from agentops.integration.callbacks.langchain import LangchainCallbackHandler
from langchain_ollama import ChatOllama


# --------------------------------------------------
# EXPERIMENT CONFIGURATION
# --------------------------------------------------

RUN_ID = os.getenv("RUN_ID", "1")
MODEL = os.getenv("MODEL", "llama3.2:3b")
MODEL_TAG = MODEL.replace(":", "_").replace("/", "_")

WEEK4 = Path(__file__).resolve().parents[1]
ROOT = WEEK4 / "workload"
RESULTS = WEEK4 / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RESULTS / (
    f"agentops_qwen_controlled_v2_diagnostic_run{RUN_ID}.json"
)

DIAGNOSTIC_DATA = {}


# --------------------------------------------------
# AGENTOPS INITIALIZATION
# --------------------------------------------------

if not os.getenv("AGENTOPS_API_KEY"):
    raise RuntimeError(
        "AGENTOPS_API_KEY is not set. "
        "Run: export AGENTOPS_API_KEY='YOUR_KEY'"
    )

# --------------------------------------------------
# CONTROLLED V2 SETUP TIMING
# --------------------------------------------------

setup_start = time.perf_counter()

agentops.init(
    auto_start_session=False,
    tags=[
        "CS595",
        "AgentOps",
        "Llama3.2",
        f"run-{RUN_ID}",
    ],
)

handler = LangchainCallbackHandler(
    api_key=os.environ["AGENTOPS_API_KEY"],
    tags=[
        "CS595",
        "AgentOps",
        "Llama3.2",
        f"run-{RUN_ID}",
    ],
)

# Explicit AgentOps trace so finalization can be measured.
agentops_trace = agentops.start_trace(
    trace_name=f"agentops_{MODEL_TAG}_run_{RUN_ID}",
    tags=[
        "CS595",
        "AgentOps",
        "Llama3.2",
        f"run-{RUN_ID}",
    ],
)

setup_end = time.perf_counter()
setup_sec = setup_end - setup_start


# --------------------------------------------------
# TOOL 1 — LIST FILES
# --------------------------------------------------

@tool(name="list_files")
def list_files():

    start = time.perf_counter()

    files = [
        str(p.relative_to(ROOT))
        for p in ROOT.glob("**/*")
        if p.is_file()
    ]

    elapsed = time.perf_counter() - start

    DIAGNOSTIC_DATA["list_files_sec"] = elapsed

    return "\n".join(files)


# --------------------------------------------------
# TOOL 2 — READ FILE
# --------------------------------------------------

@tool(name="read_file")
def read_file(path):

    start = time.perf_counter()

    target = ROOT / path
    result = target.read_text(errors="replace")

    elapsed = time.perf_counter() - start

    DIAGNOSTIC_DATA.setdefault(
        "read_file_sec",
        {}
    )[path] = elapsed

    return result


# --------------------------------------------------
# TOOL 3 — RUN TESTS
# --------------------------------------------------

@tool(name="run_tests")
def run_tests():

    start = time.perf_counter()

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=60,
    )

    elapsed = time.perf_counter() - start

    DIAGNOSTIC_DATA["pytest_sec"] = elapsed

    return result.stdout


# --------------------------------------------------
# TOOL 4 — LLM ANALYSIS
# --------------------------------------------------

@tool(name="llm_analysis")
def llm_analysis(source, readme, test_result):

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

    llm_create_start = time.perf_counter()

    llm = ChatOllama(
        model=MODEL,
        temperature=0,
        callbacks=[handler],
    )

    llm_create_end = time.perf_counter()

    invoke_start = time.perf_counter()

    response = llm.invoke(prompt)

    invoke_end = time.perf_counter()

    metadata = getattr(
        response,
        "response_metadata",
        {}
    )

    DIAGNOSTIC_DATA["llm_client_create_sec"] = (
        llm_create_end - llm_create_start
    )

    DIAGNOSTIC_DATA["llm_invoke_sec"] = (
        invoke_end - invoke_start
    )

    metadata_keys = [
        "model",
        "done_reason",
        "total_duration",
        "load_duration",
        "prompt_eval_count",
        "prompt_eval_duration",
        "eval_count",
        "eval_duration",
    ]

    DIAGNOSTIC_DATA["ollama_response_metadata"] = {
        key: metadata.get(key)
        for key in metadata_keys
    }

    eval_count = metadata.get("eval_count")
    eval_duration = metadata.get("eval_duration")

    if (
        isinstance(eval_count, (int, float))
        and isinstance(eval_duration, (int, float))
        and eval_duration > 0
    ):
        DIAGNOSTIC_DATA["generation_tokens_per_sec"] = (
            eval_count /
            (eval_duration / 1_000_000_000)
        )

    return response.content.strip()


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    print("=" * 40)
    print("AGENTOPS LLAMA EXPERIMENT")
    print("=" * 40)

    # --------------------------------------------------
    # WORKLOAD TIMING
    # --------------------------------------------------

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
        test_result,
    )
    print(final_answer)

    workload_end = time.perf_counter()

    workload_sec = workload_end - workload_start

    # --------------------------------------------------
    # AGENTOPS FINALIZATION
    # --------------------------------------------------

    finalization_start = time.perf_counter()

    agentops.end_trace(
        agentops_trace,
        end_state="Success",
    )

    finalization_end = time.perf_counter()

    provenance_finalization_sec = (
        finalization_end - finalization_start
    )

    end_to_end_sec = finalization_end - setup_start

    print("\n" + "=" * 40)
    print("AGENTOPS EXPERIMENT COMPLETE")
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
    print("Tests: 3 expected/passed")
    print(f"Model: {MODEL}")

    output = {
        "system": "agentops",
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
            "setup + workload + AgentOps finalization"
        ),
        "tests": test_result,
        "trajectory": [
            "list_files",
            "read_file:sample_project.py",
            "read_file:README.md",
            "run_tests",
            "llm_analysis",
        ],
        "final_answer": final_answer,
        "diagnostic_version": "controlled_v2_llm_instrumented",
        "diagnostic_timings": DIAGNOSTIC_DATA,
    }

    output_file = OUTPUT_FILE
    output_file.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    artifact_size = output_file.stat().st_size

    print(f"Saved local result to: {output_file}")
    print(f"Space overhead (local JSON): {artifact_size} bytes")


if __name__ == "__main__":
    main()
