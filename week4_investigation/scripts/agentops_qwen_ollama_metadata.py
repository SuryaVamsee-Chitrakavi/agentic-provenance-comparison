import json
import os
import subprocess
import sys
import time
from pathlib import Path

import agentops
from agentops.sdk.decorators import trace, tool
from agentops.integration.callbacks.langchain import LangchainCallbackHandler
from langchain_ollama import ChatOllama


RUN_ID = os.getenv("RUN_ID", "1")
MODEL = os.getenv("MODEL", "qwen2.5-coder:3b")
MODEL_TAG = MODEL.replace(":", "_").replace("/", "_")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEEK4 = PROJECT_ROOT / "week4"
INVESTIGATION = PROJECT_ROOT / "week4_investigation"

ROOT = WEEK4 / "workload"

RESULTS = (
    INVESTIGATION
    / "results"
    / "agentops_qwen_diagnostic"
)

RESULTS.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    RESULTS
    / f"agentops_{MODEL_TAG}_ollama_metadata_run{RUN_ID}.json"
)

PROCESS_START = time.perf_counter()


# =========================================================
# AGENTOPS INITIALIZATION
# =========================================================

init_start = time.perf_counter()

if not os.getenv("AGENTOPS_API_KEY"):
    raise RuntimeError("AGENTOPS_API_KEY is not set")

agentops.init(
    auto_start_session=False,
    tags=[
        "CS595",
        "AgentOps",
        "Qwen2.5-Coder",
        f"diag-run-{RUN_ID}",
    ],
)

init_end = time.perf_counter()

agentops_init_sec = init_end - init_start


# =========================================================
# CALLBACK HANDLER CREATION
# =========================================================

handler_start = time.perf_counter()

handler = LangchainCallbackHandler(
    api_key=os.environ["AGENTOPS_API_KEY"],
    tags=[
        "CS595",
        "AgentOps",
        "Qwen2.5-Coder",
        f"diag-run-{RUN_ID}",
    ],
)

handler_end = time.perf_counter()

handler_create_sec = handler_end - handler_start


stage = {}


# =========================================================
# TOOL 1
# =========================================================

@tool(name="list_files")
def list_files():

    inner_start = time.perf_counter()

    result = "\n".join(
        str(p.relative_to(ROOT))
        for p in ROOT.glob("**/*")
        if p.is_file()
    )

    stage["list_files_inner_sec"] = (
        time.perf_counter() - inner_start
    )

    return result


# =========================================================
# TOOL 2
# =========================================================

@tool(name="read_file")
def read_file(path):

    inner_start = time.perf_counter()

    result = (
        ROOT / path
    ).read_text(errors="replace")

    stage[
        f"read_file_{path}_inner_sec"
    ] = time.perf_counter() - inner_start

    return result


# =========================================================
# TOOL 3
# =========================================================

@tool(name="run_tests")
def run_tests():

    inner_start = time.perf_counter()

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
        ],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=60,
    )

    stage["pytest_inner_sec"] = (
        time.perf_counter() - inner_start
    )

    return result.stdout


# =========================================================
# TOOL 4 — LLM
# =========================================================

@tool(name="llm_analysis")
def llm_analysis(
    source,
    readme,
    test_result,
):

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

    # ---------------------------------------------
    # ChatOllama construction
    # ---------------------------------------------

    llm_create_start = time.perf_counter()

    llm = ChatOllama(
        model=MODEL,
        temperature=0,
        callbacks=[handler],
    )

    llm_create_end = time.perf_counter()

    # ---------------------------------------------
    # Actual invoke
    # ---------------------------------------------

    invoke_start = time.perf_counter()

    response = llm.invoke(prompt)

    invoke_end = time.perf_counter()

    # Capture Ollama-native inference measurements.
    metadata = getattr(response, "response_metadata", {}) or {}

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

    stage["ollama_response_metadata"] = {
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
        stage["ollama_generation_tokens_per_sec"] = (
            eval_count / (eval_duration / 1_000_000_000)
        )

    stage["llm_client_create_sec"] = (
        llm_create_end - llm_create_start
    )

    stage["llm_invoke_sec"] = (
        invoke_end - invoke_start
    )

    return response.content.strip()


# =========================================================
# MAIN TRACE
# =========================================================

@trace(
    name=f"agentops_{MODEL_TAG}_diagnostic_run_{RUN_ID}",
    tags=[
        "CS595",
        "AgentOps",
        "Qwen2.5-Coder",
        f"diag-run-{RUN_ID}",
    ],
)
def main():

    workload_start = time.perf_counter()

    # ---------------------------------------------
    # LIST FILES
    # ---------------------------------------------

    t = time.perf_counter()

    files_result = list_files()

    stage["list_files_total_sec"] = (
        time.perf_counter() - t
    )

    # ---------------------------------------------
    # SOURCE
    # ---------------------------------------------

    t = time.perf_counter()

    source = read_file(
        "sample_project.py"
    )

    stage["read_source_total_sec"] = (
        time.perf_counter() - t
    )

    # ---------------------------------------------
    # README
    # ---------------------------------------------

    t = time.perf_counter()

    readme = read_file(
        "README.md"
    )

    stage["read_readme_total_sec"] = (
        time.perf_counter() - t
    )

    # ---------------------------------------------
    # PYTEST
    # ---------------------------------------------

    t = time.perf_counter()

    test_result = run_tests()

    stage["pytest_total_sec"] = (
        time.perf_counter() - t
    )

    # ---------------------------------------------
    # LLM
    # ---------------------------------------------

    t = time.perf_counter()

    final_answer = llm_analysis(
        source,
        readme,
        test_result,
    )

    stage["llm_analysis_tool_total_sec"] = (
        time.perf_counter() - t
    )

    workload_end = time.perf_counter()

    return {
        "system": "agentops",
        "model": MODEL,
        "run_id": RUN_ID,
        "diagnostic_version": "qwen_stage_timing_v1",

        "agentops_init_sec":
            agentops_init_sec,

        "handler_create_sec":
            handler_create_sec,

        "setup_before_main_sec":
            workload_start - PROCESS_START,

        "main_internal_end_to_end_sec":
            workload_end - workload_start,

        "workload_sec":
            workload_end - workload_start,

        "stage_timings":
            stage,

        "llm_calls": 1,
        "tool_calls": 4,

        "test_result":
            test_result.strip(),

        "final_answer":
            final_answer,
    }


# =========================================================
# OUTER TIMER
# =========================================================

outer_start = time.perf_counter()

result = main()

outer_end = time.perf_counter()


# This captures time spent by the @trace wrapper
# outside the body of main().
result["trace_wrapper_overhead_sec"] = (
    outer_end
    - outer_start
    - result[
        "main_internal_end_to_end_sec"
    ]
)

result[
    "python_elapsed_until_after_main_sec"
] = (
    outer_end
    - PROCESS_START
)


OUTPUT_FILE.write_text(
    json.dumps(
        result,
        indent=2,
    ),
    encoding="utf-8",
)


# =========================================================
# PRINT DIAGNOSTIC SUMMARY
# =========================================================

print()
print("=" * 60)
print("AGENTOPS + QWEN DIAGNOSTIC")
print("=" * 60)

print(
    f"Run ID: {RUN_ID}"
)

print(
    f"Model: {MODEL}"
)

print(
    f"AgentOps init: "
    f"{agentops_init_sec:.6f} s"
)

print(
    f"Handler creation: "
    f"{handler_create_sec:.6f} s"
)

print(
    f"Main workload: "
    f"{result['main_internal_end_to_end_sec']:.6f} s"
)

print(
    f"Trace wrapper overhead: "
    f"{result['trace_wrapper_overhead_sec']:.6f} s"
)

print(
    f"Python elapsed through main: "
    f"{result['python_elapsed_until_after_main_sec']:.6f} s"
)

print()
print("----- STAGE TIMINGS -----")

for key, value in stage.items():

    if isinstance(value, (int, float)):
        print(f"{key}: {value:.6f} s")

    elif isinstance(value, dict):
        print(f"{key}:")
        for metadata_key, metadata_value in value.items():
            print(f"    {metadata_key}: {metadata_value}")

    else:
        print(f"{key}: {value}")

print()
print(
    f"Saved: {OUTPUT_FILE}"
)
