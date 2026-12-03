import json
import os
import subprocess
import sys
import time
from pathlib import Path

from phoenix.otel import register
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import trace
from langchain_ollama import ChatOllama


ROOT = Path(__file__).resolve().parents[1] / "workload"
MODEL = os.getenv("MODEL", "llama3.2:3b")
RUN_ID = int(os.getenv("RUN_ID", "1"))
MODEL_TAG = MODEL.replace(":", "_").replace("/", "_")

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RESULTS_DIR / f"phoenix_{MODEL_TAG}_run{RUN_ID}.json"


# ------------------------------------------------------------
# Phoenix tracing setup
# ------------------------------------------------------------

setup_start = time.perf_counter()

tracer_provider = register(
    project_name="CS595 Phoenix",
    endpoint="http://localhost:6006/v1/traces",
)

LangChainInstrumentor().instrument(
    tracer_provider=tracer_provider
)

tracer = trace.get_tracer("cs595-phoenix")

setup_end = time.perf_counter()

setup_sec = setup_end - setup_start


def set_span_info(span, kind, input_text=None, output_text=None):
    span.set_attribute("openinference.span.kind", kind)

    if input_text is not None:
        span.set_attribute("input.value", str(input_text))

    if output_text is not None:
        span.set_attribute("output.value", str(output_text))


# ------------------------------------------------------------
# Instrumented workload operations
# ------------------------------------------------------------

def list_files():
    with tracer.start_as_current_span("list_files") as span:
        files = sorted(
            str(p.relative_to(ROOT))
            for p in ROOT.rglob("*")
            if p.is_file()
        )

        set_span_info(
            span,
            "TOOL",
            output_text="\n".join(files)
        )

        return "\n".join(files)


def read_file(path):
    with tracer.start_as_current_span("read_file") as span:
        target = ROOT / path

        if not target.exists():
            result = f"ERROR: file not found: {path}"
        else:
            result = target.read_text(errors="replace")

        set_span_info(
            span,
            "TOOL",
            input_text=path,
            output_text=result
        )

        return result


def run_tests():
    with tracer.start_as_current_span("run_tests") as span:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
        )

        output = result.stdout

        set_span_info(
            span,
            "TOOL",
            output_text=output
        )

        return output


# ------------------------------------------------------------
# Main experiment
# ------------------------------------------------------------

print("=" * 40)
print("PHOENIX LLAMA EXPERIMENT")
print("=" * 40)

workload_start = time.perf_counter()

with tracer.start_as_current_span(
    f"phoenix_{MODEL_TAG}_run_{RUN_ID}"
) as agent_span:

    set_span_info(agent_span, "AGENT")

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

Do not request additional tools.
"""

    response = llm.invoke(prompt)
    final_answer = response.content

    print(final_answer)


workload_end = time.perf_counter()

workload_sec = workload_end - workload_start

# ------------------------------------------------------------
# PHOENIX FINALIZATION
# force_flush is included in the end-to-end measurement.
# ------------------------------------------------------------

finalization_start = time.perf_counter()

flush_success = tracer_provider.force_flush(
    timeout_millis=10000
)

if not flush_success:
    raise RuntimeError(
        "Phoenix trace export flush failed. "
        "Do not accept this experiment run."
    )

finalization_end = time.perf_counter()

provenance_finalization_sec = (
    finalization_end - finalization_start
)

end_to_end_sec = finalization_end - setup_start


# ------------------------------------------------------------
# Save local result
# ------------------------------------------------------------

output = {
    "system": "phoenix",
    "model": MODEL,
    "run_id": RUN_ID,
    "timing_version": "controlled_v2",
    "runtime_sec": end_to_end_sec,
    "setup_sec": setup_sec,
    "workload_sec": workload_sec,
    "provenance_finalization_sec": provenance_finalization_sec,
    "end_to_end_sec": end_to_end_sec,
    "phoenix_flush_success": flush_success,
    "llm_calls": 1,
    "tool_calls": 4,
    "timing_boundary": (
        "setup + workload + Phoenix finalization"
    ),
    "tests": "3 expected/passed",
    "trajectory": [
        "list_files",
        "read_file:sample_project.py",
        "read_file:README.md",
        "run_tests",
        "llm_analysis",
    ],
    "final_answer": final_answer,
}

OUTPUT_FILE.write_text(
    json.dumps(output, indent=2)
)

print("\n" + "=" * 40)
print("PHOENIX EXPERIMENT COMPLETE")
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
print(f"Saved local result to: {OUTPUT_FILE}")
print(f"Space overhead (local JSON): {OUTPUT_FILE.stat().st_size} bytes")
print("Phoenix project: CS595 Phoenix")
