import os
import sys
import time
import subprocess
from pathlib import Path
from typing import TypedDict

from langchain_ollama import ChatOllama


MODEL = os.getenv("MODEL", "llama3.2:3b")
SYSTEM = os.getenv("SYSTEM", "baseline")
RUN_ID = os.getenv("RUN_ID", "1")

ROOT = Path(__file__).resolve().parents[2] / "week4" / "workload"


PROMPT_TEMPLATE = """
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


def list_files():
    return [
        str(p.relative_to(ROOT))
        for p in ROOT.rglob("*")
        if p.is_file()
    ]


def read_file(path):
    return (ROOT / path).read_text(errors="replace")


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


def print_metadata(metadata):
    print()
    print("===== OLLAMA RESPONSE METADATA =====")

    for key, value in metadata.items():
        print(f"{key}: {value}")

    print()
    print("===== IMPORTANT TIMING FIELDS =====")

    timing_keys = [
        "total_duration",
        "load_duration",
        "prompt_eval_duration",
        "eval_duration",
        "prompt_eval_count",
        "eval_count",
    ]

    for key in timing_keys:
        value = metadata.get(key, "NOT_AVAILABLE")

        if (
            isinstance(value, (int, float))
            and key.endswith("_duration")
        ):
            print(
                f"{key}: "
                f"{value} ns = "
                f"{value / 1_000_000_000:.6f} s"
            )
        else:
            print(f"{key}: {value}")

    # Useful derived metric
    eval_duration = metadata.get("eval_duration")
    eval_count = metadata.get("eval_count")

    if (
        isinstance(eval_duration, (int, float))
        and isinstance(eval_count, (int, float))
        and eval_count > 0
    ):
        tokens_per_sec = (
            eval_count /
            (eval_duration / 1_000_000_000)
        )

        print()
        print(
            f"Generation speed: "
            f"{tokens_per_sec:.3f} tokens/sec"
        )


# ============================================================
# BASELINE
# ============================================================

def run_baseline():

    print("=" * 75)
    print("STEP 6 — BASELINE LLM METADATA AUDIT")
    print("=" * 75)

    print(f"System: {SYSTEM}")
    print(f"Model:  {MODEL}")
    print(f"Run ID: {RUN_ID}")

    setup_start = time.perf_counter()

    setup_end = setup_start
    setup_sec = 0.0

    workload_start = time.perf_counter()

    print()
    print("1. LIST FILES")
    files = list_files()

    print()
    print("2. READ SOURCE")
    source = read_file("sample_project.py")

    print()
    print("3. READ README")
    readme = read_file("README.md")

    print()
    print("4. RUN TESTS")
    test_result = run_tests()

    print(test_result)

    llm = ChatOllama(
        model=MODEL,
        temperature=0,
    )

    prompt = PROMPT_TEMPLATE.format(
        source=source,
        readme=readme,
        test_result=test_result,
    )

    print()
    print("5. LLM INVOCATION")

    llm_start = time.perf_counter()

    response = llm.invoke(prompt)

    llm_wall = time.perf_counter() - llm_start

    workload_end = time.perf_counter()

    workload_sec = workload_end - workload_start
    end_to_end_sec = workload_end - setup_start

    print()
    print("=" * 75)
    print("BASELINE RESULTS")
    print("=" * 75)

    print(f"Setup:             {setup_sec:.6f} s")
    print(f"LLM wall time:     {llm_wall:.6f} s")
    print(f"Workload:          {workload_sec:.6f} s")
    print(f"End-to-end:        {end_to_end_sec:.6f} s")

    print_metadata(
        getattr(response, "response_metadata", {})
    )

    print()
    print("===== OLLAMA STATE =====")
    os.system("ollama ps")

    print()
    print("BASELINE STEP 6 COMPLETE")


# ============================================================
# LANGGRAPH
# ============================================================

class AgentState(TypedDict, total=False):
    files: str
    source: str
    readme: str
    test_result: str
    final_answer: str
    trajectory: list
    llm_metadata: dict
    llm_wall_time: float


def run_langgraph():
    from langgraph.graph import StateGraph, START, END
    from langgraph.checkpoint.memory import InMemorySaver


    print("=" * 75)
    print("STEP 6 — LANGGRAPH LLM METADATA AUDIT")
    print("=" * 75)

    print(f"System: {SYSTEM}")
    print(f"Model:  {MODEL}")
    print(f"Run ID: {RUN_ID}")

    def list_files_node(state: AgentState):

        files = [
            str(p.relative_to(ROOT))
            for p in ROOT.rglob("*")
            if p.is_file()
        ]

        return {
            "files": "\n".join(files),
            "trajectory": state.get("trajectory", []) + [
                {"type": "tool", "action": "list_files"}
            ],
        }

    def read_source_node(state: AgentState):

        return {
            "source": read_file("sample_project.py"),
            "trajectory": state.get("trajectory", []) + [
                {
                    "type": "tool",
                    "action": "read_file:sample_project.py",
                }
            ],
        }

    def read_readme_node(state: AgentState):

        return {
            "readme": read_file("README.md"),
            "trajectory": state.get("trajectory", []) + [
                {
                    "type": "tool",
                    "action": "read_file:README.md",
                }
            ],
        }

    def run_tests_node(state: AgentState):

        test_result = run_tests()

        return {
            "test_result": test_result,
            "trajectory": state.get("trajectory", []) + [
                {
                    "type": "tool",
                    "action": "run_tests",
                }
            ],
        }

    def llm_analysis_node(state: AgentState):

        llm = ChatOllama(
            model=MODEL,
            temperature=0,
        )

        prompt = PROMPT_TEMPLATE.format(
            source=state["source"],
            readme=state["readme"],
            test_result=state["test_result"],
        )

        llm_start = time.perf_counter()

        response = llm.invoke(prompt)

        llm_wall = time.perf_counter() - llm_start

        return {
            "final_answer": response.content,
            "llm_metadata": getattr(
                response,
                "response_metadata",
                {},
            ),
            "llm_wall_time": llm_wall,
            "trajectory": state.get("trajectory", []) + [
                {
                    "type": "llm",
                    "action": "llm_analysis",
                }
            ],
        }

    # --------------------------------------------------------
    # LANGGRAPH SETUP
    # --------------------------------------------------------

    setup_start = time.perf_counter()

    builder = StateGraph(AgentState)

    builder.add_node("list_files", list_files_node)
    builder.add_node("read_source", read_source_node)
    builder.add_node("read_readme", read_readme_node)
    builder.add_node("run_tests", run_tests_node)
    builder.add_node("llm_analysis", llm_analysis_node)

    builder.add_edge(START, "list_files")
    builder.add_edge("list_files", "read_source")
    builder.add_edge("read_source", "read_readme")
    builder.add_edge("read_readme", "run_tests")
    builder.add_edge("run_tests", "llm_analysis")
    builder.add_edge("llm_analysis", END)

    checkpointer = InMemorySaver()

    graph = builder.compile(
        checkpointer=checkpointer
    )

    setup_end = time.perf_counter()

    setup_sec = setup_end - setup_start

    config = {
        "configurable": {
            "thread_id": f"step6-langgraph-{RUN_ID}"
        }
    }

    initial_state: AgentState = {
        "trajectory": []
    }

    # --------------------------------------------------------
    # WORKLOAD
    # --------------------------------------------------------

    workload_start = time.perf_counter()

    result = graph.invoke(
        initial_state,
        config,
    )

    workload_end = time.perf_counter()

    workload_sec = workload_end - workload_start

    # --------------------------------------------------------
    # PROVENANCE FINALIZATION
    # --------------------------------------------------------

    finalization_start = time.perf_counter()

    history = list(
        graph.get_state_history(config)
    )

    finalization_end = time.perf_counter()

    provenance_finalization_sec = (
        finalization_end - finalization_start
    )

    end_to_end_sec = (
        finalization_end - setup_start
    )

    print()
    print("=" * 75)
    print("LANGGRAPH RESULTS")
    print("=" * 75)

    print(f"Setup:                     {setup_sec:.6f} s")
    print(
        f"LLM wall time:             "
        f"{result.get('llm_wall_time', 'N/A')}"
    )
    print(f"Workload:                  {workload_sec:.6f} s")
    print(
        f"Provenance finalization:   "
        f"{provenance_finalization_sec:.6f} s"
    )
    print(f"End-to-end:                {end_to_end_sec:.6f} s")
    print(f"Checkpoints:               {len(history)}")

    print_metadata(
        result.get("llm_metadata", {})
    )

    print()
    print("===== OLLAMA STATE =====")
    os.system("ollama ps")

    print()
    print("LANGGRAPH STEP 6 COMPLETE")


# ============================================================
# MAIN
# ============================================================

if SYSTEM.lower() == "baseline":
    run_baseline()

elif SYSTEM.lower() == "langgraph":
    run_langgraph()

else:
    print("ERROR: SYSTEM must be baseline or langgraph")
    sys.exit(1)

