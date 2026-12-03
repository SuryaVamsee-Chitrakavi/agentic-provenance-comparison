import sys
import os
import json
import subprocess
import time
from pathlib import Path
from typing import TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver


ROOT = Path(__file__).resolve().parents[2] / "week4" / "workload"
MODEL = os.getenv("MODEL", "llama3.2:3b")
RUN_ID = os.getenv("RUN_ID", "1")
MODEL_TAG = MODEL.replace(":", "_").replace("/", "_")


class AgentState(TypedDict, total=False):
    files: str
    source: str
    readme: str
    test_result: str
    final_answer: str
    trajectory: list


def list_files(state: AgentState):
    files = [
        str(p.relative_to(ROOT))
        for p in ROOT.rglob("*")
        if p.is_file()
    ]

    result = "\n".join(files)

    trajectory = state.get("trajectory", []) + [{
        "step": len(state.get("trajectory", [])) + 1,
        "type": "tool",
        "action": "list_files"
    }]

    return {
        "files": result,
        "trajectory": trajectory
    }


def read_source(state: AgentState):
    path = ROOT / "sample_project.py"
    source = path.read_text(errors="replace")

    trajectory = state.get("trajectory", []) + [{
        "step": len(state.get("trajectory", [])) + 1,
        "type": "tool",
        "action": "read_file",
        "path": "sample_project.py"
    }]

    return {
        "source": source,
        "trajectory": trajectory
    }


def read_readme(state: AgentState):
    path = ROOT / "README.md"
    readme = path.read_text(errors="replace")

    trajectory = state.get("trajectory", []) + [{
        "step": len(state.get("trajectory", [])) + 1,
        "type": "tool",
        "action": "read_file",
        "path": "README.md"
    }]

    return {
        "readme": readme,
        "trajectory": trajectory
    }


def run_tests(state: AgentState):
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=60
    )

    test_result = result.stdout

    trajectory = state.get("trajectory", []) + [{
        "step": len(state.get("trajectory", [])) + 1,
        "type": "tool",
        "action": "run_command",
        "command": "python -m pytest -q"
    }]

    return {
        "test_result": test_result,
        "trajectory": trajectory
    }


def llm_analysis(state: AgentState):
    llm = ChatOllama(
        model=MODEL,
        temperature=0
    )

    prompt = f"""
You analyzed a small Python project.

SOURCE:
{state["source"]}

README:
{state["readme"]}

TEST RESULT:
{state["test_result"]}

Give a concise final answer containing:

1. What calculate_final_price does.
2. The expected final price for price=100, quantity=3, discount=10 percent.
3. Whether the tests passed.

Do not request any additional tools.
"""

    response = llm.invoke(prompt)

    trajectory = state.get("trajectory", []) + [{
        "step": len(state.get("trajectory", [])) + 1,
        "type": "llm",
        "action": "llm_analysis"
    }]

    return {
        "final_answer": response.content,
        "trajectory": trajectory
    }


# ---------------------------------------------------------
# BUILD LANGGRAPH
# ---------------------------------------------------------

builder = StateGraph(AgentState)

builder.add_node("list_files", list_files)
builder.add_node("read_source", read_source)
builder.add_node("read_readme", read_readme)
builder.add_node("run_tests", run_tests)
builder.add_node("llm_analysis", llm_analysis)

builder.add_edge(START, "list_files")
builder.add_edge("list_files", "read_source")
builder.add_edge("read_source", "read_readme")
builder.add_edge("read_readme", "run_tests")
builder.add_edge("run_tests", "llm_analysis")
builder.add_edge("llm_analysis", END)

print("==============================")
print("LANGGRAPH CHECKPOINT EXPERIMENT")
print("==============================")

# --------------------------------------------------
# CONTROLLED V2 TIMING
# --------------------------------------------------

setup_start = time.perf_counter()

# LangGraph checkpointing setup
checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)

config = {
    "configurable": {
        "thread_id": f"langgraph-run-{RUN_ID}"
    }
}

initial_state: AgentState = {
    "trajectory": []
}

setup_end = time.perf_counter()

setup_sec = setup_end - setup_start

# --------------------------------------------------
# WORKLOAD TIMING
# --------------------------------------------------

workload_start = time.perf_counter()

result = graph.invoke(
    initial_state,
    config
)

workload_end = time.perf_counter()

workload_sec = workload_end - workload_start

# --------------------------------------------------
# LANGGRAPH PROVENANCE FINALIZATION
#
# Retrieve checkpoint history inside the measured
# end-to-end path.
# --------------------------------------------------

finalization_start = time.perf_counter()

history = list(
    graph.get_state_history(config)
)

finalization_end = time.perf_counter()

provenance_finalization_sec = (
    finalization_end - finalization_start
)

end_to_end_sec = finalization_end - setup_start

print("\n1. FINAL RESULT")
print(result["final_answer"])

print("\n2. TRAJECTORY")
for item in result["trajectory"]:
    print(item)

print("\n3. CHECKPOINT INFORMATION")
print(f"Number of checkpoints: {len(history)}")

print("\n4. LANGGRAPH EXPERIMENT COMPLETE")
print(f"Setup: {setup_sec:.6f} seconds")
print(f"Workload: {workload_sec:.6f} seconds")
print(
    f"Provenance finalization: "
    f"{provenance_finalization_sec:.6f} seconds"
)
print(f"End-to-end: {end_to_end_sec:.6f} seconds")
print("LLM calls: 1")
print("Tool calls: 4")

# Save checkpoint history for later analysis.
output = {
    "system": "langgraph_checkpoint",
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
        "setup + workload + LangGraph checkpoint finalization"
    ),
    "trajectory": result["trajectory"],
    "checkpoint_count": len(history),
    "checkpoints": [
        {
            "values": snapshot.values,
            "metadata": snapshot.metadata
        }
        for snapshot in history
    ]
}

output_file = (
    Path(__file__).resolve().parents[1]
    / "results"
    / f"langgraph_{MODEL_TAG}_run{RUN_ID}.json"
)

output_file.parent.mkdir(parents=True, exist_ok=True)
output_file.write_text(
    json.dumps(output, indent=2, default=str)
)

print(f"Saved checkpoint data to: {output_file}")
