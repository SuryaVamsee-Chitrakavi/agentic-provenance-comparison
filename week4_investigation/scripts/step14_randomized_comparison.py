import os
import sys
import time
import json
import random
import subprocess
from pathlib import Path
from typing import TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

# ============================================================
# CONTROLLED EXPERIMENT CONFIGURATION
# ============================================================

MODEL = "llama3.2:3b"

SEED = 42
NUM_PREDICT = 128
TEMPERATURE = 0
TOP_P = 1.0
TOP_K = 40
REPEAT_PENALTY = 1.0
KEEP_ALIVE = "10m"

ROOT = Path(__file__).resolve().parents[2] / "week4" / "workload"

NUM_TRIALS = 6

RANDOM_SEED = 20261115

# ============================================================
# COMMON WORKLOAD
# ============================================================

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


def make_prompt(source, readme, test_result):

    return f"""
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


# ============================================================
# LLM
# ============================================================

def create_llm():

    return ChatOllama(
        model=MODEL,
        temperature=TEMPERATURE,
        seed=SEED,
        num_predict=NUM_PREDICT,
        top_p=TOP_P,
        top_k=TOP_K,
        repeat_penalty=REPEAT_PENALTY,
        keep_alive=KEEP_ALIVE,
    )


def extract_metadata(response):

    metadata = getattr(response, "response_metadata", {})

    result = {}

    for key in [
        "total_duration",
        "load_duration",
        "prompt_eval_duration",
        "eval_duration",
        "prompt_eval_count",
        "eval_count",
    ]:

        value = metadata.get(key)

        if value is not None:
            result[key] = value

    return result


def ns_to_sec(value):

    if isinstance(value, (int, float)):
        return value / 1_000_000_000

    return None


# ============================================================
# WARM-UP
# ============================================================

def warmup():

    print("      Warm-up...")

    llm = ChatOllama(
        model=MODEL,
        temperature=0,
        seed=SEED,
        num_predict=1,
        top_p=TOP_P,
        top_k=TOP_K,
        repeat_penalty=REPEAT_PENALTY,
        keep_alive=KEEP_ALIVE,
    )

    start = time.perf_counter()

    response = llm.invoke(
        "Return exactly: WARMUP"
    )

    elapsed = time.perf_counter() - start

    metadata = extract_metadata(response)

    print(
        f"      Warm-up wall time: "
        f"{elapsed:.3f} s"
    )

    load = ns_to_sec(
        metadata.get("load_duration")
    )

    if load is not None:
        print(
            f"      Warm-up model load: "
            f"{load:.3f} s"
        )


# ============================================================
# BASELINE
# ============================================================

def run_baseline():

    print("      Running BASELINE")

    system_start = time.perf_counter()

    # -----------------------------
    # FILE WORK
    # -----------------------------

    files_start = time.perf_counter()

    files = list_files()

    files_time = (
        time.perf_counter()
        - files_start
    )

    # -----------------------------
    # SOURCE
    # -----------------------------

    source_start = time.perf_counter()

    source = read_file(
        "sample_project.py"
    )

    source_time = (
        time.perf_counter()
        - source_start
    )

    # -----------------------------
    # README
    # -----------------------------

    readme_start = time.perf_counter()

    readme = read_file(
        "README.md"
    )

    readme_time = (
        time.perf_counter()
        - readme_start
    )

    # -----------------------------
    # TESTS
    # -----------------------------

    tests_start = time.perf_counter()

    test_result = run_tests()

    tests_time = (
        time.perf_counter()
        - tests_start
    )

    # -----------------------------
    # PROMPT
    # -----------------------------

    prompt = make_prompt(
        source,
        readme,
        test_result,
    )

    # -----------------------------
    # LLM
    # -----------------------------

    llm = create_llm()

    llm_start = time.perf_counter()

    response = llm.invoke(prompt)

    llm_wall = (
        time.perf_counter()
        - llm_start
    )

    # -----------------------------
    # END
    # -----------------------------

    system_end = time.perf_counter()

    total = (
        system_end
        - system_start
    )

    metadata = extract_metadata(response)

    return {
        "system": "baseline",
        "total_sec": total,
        "llm_wall_sec": llm_wall,
        "files_sec": files_time,
        "source_sec": source_time,
        "readme_sec": readme_time,
        "tests_sec": tests_time,
        "framework_non_llm_sec": (
            total - llm_wall
        ),
        "response_chars": len(
            response.content
        ),
        "metadata": metadata,
    }


# ============================================================
# LANGGRAPH
# ============================================================

class AgentState(TypedDict, total=False):
    files: str
    source: str
    readme: str
    test_result: str
    final_answer: str
    llm_wall_sec: float
    llm_metadata: dict


def run_langgraph():

    print("      Running LANGGRAPH")

    checkpoint = InMemorySaver()

     # -----------------------------
    # GRAPH NODES
    # -----------------------------

    def node_list_files(state):

        files = list_files()

        return {
            "files": "\n".join(files)
        }


    def node_read_source(state):

        return {
            "source": read_file(
                "sample_project.py"
            )
        }


    def node_read_readme(state):

        return {
            "readme": read_file(
                "README.md"
            )
        }


    def node_run_tests(state):

        return {
            "test_result": run_tests()
        }


    def node_llm_analysis(state):

        prompt = make_prompt(
            state["source"],
            state["readme"],
            state["test_result"],
        )

        llm = create_llm()

        llm_start = time.perf_counter()

        response = llm.invoke(prompt)

        llm_wall = (
            time.perf_counter()
            - llm_start
        )

        return {
            "final_answer": response.content,
            "llm_wall_sec": llm_wall,
            "llm_metadata": extract_metadata(
                response
            ),
        }


    # -----------------------------
    # BUILD GRAPH
    # -----------------------------

    graph_setup_start = time.perf_counter()

    builder = StateGraph(AgentState)

    builder.add_node(
        "list_files",
        node_list_files
    )

    builder.add_node(
        "read_source",
        node_read_source
    )

    builder.add_node(
        "read_readme",
        node_read_readme
    )

    builder.add_node(
        "run_tests",
        node_run_tests
    )

    builder.add_node(
        "llm_analysis",
        node_llm_analysis
    )

    builder.add_edge(
        START,
        "list_files"
    )

    builder.add_edge(
        "list_files",
        "read_source"
    )

    builder.add_edge(
        "read_source",
        "read_readme"
    )

    builder.add_edge(
        "read_readme",
        "run_tests"
    )

    builder.add_edge(
        "run_tests",
        "llm_analysis"
    )

    builder.add_edge(
        "llm_analysis",
        END
    )

    graph = builder.compile(
        checkpointer=checkpoint
    )

    graph_setup_sec = (
        time.perf_counter()
        - graph_setup_start
    )

    # -----------------------------
    # GRAPH EXECUTION
    # -----------------------------

    config = {
        "configurable": {
            "thread_id":
                f"step14-{time.time_ns()}"
        }
    }

    workload_start = time.perf_counter()

    result = graph.invoke(
        {},
        config
    )

    workload_end = time.perf_counter()

    workload_sec = (
        workload_end
        - workload_start
    )

    # -----------------------------
    # CHECKPOINT FINALIZATION
    # -----------------------------

    finalization_start = (
        time.perf_counter()
    )

    history = list(
        graph.get_state_history(
            config
        )
    )

    finalization_end = (
        time.perf_counter()
    )

    finalization_sec = (
        finalization_end
        - finalization_start
    )

    total = (
        finalization_end
        - workload_start
    )

    llm_wall = result.get(
        "llm_wall_sec",
        0.0
    )

    return {
        "system": "langgraph",
        "total_sec": total,
        "workload_sec": workload_sec,
        "llm_wall_sec": llm_wall,
        "graph_setup_sec": graph_setup_sec,
        "provenance_finalization_sec":
            finalization_sec,
        "framework_non_llm_sec": (
            total - llm_wall
        ),
        "checkpoints": len(history),
        "response_chars": len(
            result["final_answer"]
        ),
        "metadata": result.get(
            "llm_metadata",
            {}
        ),
    }


# ============================================================
# PRINT METADATA
# ============================================================

def print_metadata(metadata):

    for key in [
        "total_duration",
        "load_duration",
        "prompt_eval_duration",
        "eval_duration",
        "prompt_eval_count",
        "eval_count",
    ]:

        value = metadata.get(key)

        if value is None:
            continue

        if key.endswith("_duration"):

            print(
                f"        {key}: "
                f"{ns_to_sec(value):.6f} s"
            )

        else:

            print(
                f"        {key}: "
                f"{value}"
            )

    eval_count = metadata.get(
        "eval_count"
    )

    eval_duration = metadata.get(
        "eval_duration"
    )

    if (
        isinstance(eval_count, (int, float))
        and
        isinstance(
            eval_duration,
            (int, float)
        )
        and eval_duration > 0
    ):

        speed = (
            eval_count
            /
            (
                eval_duration
                / 1_000_000_000
            )
        )

        print(
            f"        generation speed: "
            f"{speed:.3f} tok/s"
        )


# ============================================================
# RANDOMIZED EXPERIMENT
# ============================================================

print("=" * 80)
print("STEP 14 — RANDOMIZED WARM BASELINE vs LANGGRAPH")
print("=" * 80)

print()
print("MODEL CONFIGURATION")
print("-------------------")
print(f"Model:             {MODEL}")
print(f"Temperature:       {TEMPERATURE}")
print(f"Seed:               {SEED}")
print(f"num_predict:       {NUM_PREDICT}")
print(f"top_p:              {TOP_P}")
print(f"top_k:              {TOP_K}")
print(f"repeat_penalty:     {REPEAT_PENALTY}")
print(f"keep_alive:         {KEEP_ALIVE}")
print(f"Trials:              {NUM_TRIALS}")
print(f"Random seed:        {RANDOM_SEED}")

# ------------------------------------------------------------
# BALANCED RANDOM ORDER
# ------------------------------------------------------------

orders = (
    ["baseline"] * 3
    +
    ["langgraph"] * 3
)

rng = random.Random(
    RANDOM_SEED
)

rng.shuffle(orders)

print()
print("EXECUTION ORDER")
print("---------------")

for i, first in enumerate(
    orders,
    start=1
):

    second = (
        "langgraph"
        if first == "baseline"
        else "baseline"
    )

    print(
        f"Trial {i}: "
        f"{first} -> {second}"
    )


# ------------------------------------------------------------
# RUN TRIALS
# ------------------------------------------------------------

results = []

for trial_number, first_system in enumerate(
    orders,
    start=1
):

    second_system = (
        "langgraph"
        if first_system == "baseline"
        else "baseline"
    )

    print()
    print("=" * 80)
    print(
        f"TRIAL {trial_number}/"
        f"{NUM_TRIALS}"
    )
    print(
        f"ORDER: "
        f"{first_system} -> "
        f"{second_system}"
    )
    print("=" * 80)

    # --------------------------------------------------------
    # WARM-UP
    # --------------------------------------------------------

    warmup()

    # --------------------------------------------------------
    # FIRST SYSTEM
    # --------------------------------------------------------

    print()
    print(
        f"1. {first_system.upper()}"
    )

    if first_system == "baseline":
        first_result = run_baseline()
    else:
        first_result = run_langgraph()

    first_result["trial"] = (
        trial_number
    )

    first_result["position"] = "first"

    print(
        f"      Total: "
        f"{first_result['total_sec']:.6f} s"
    )

    print(
        f"      LLM wall: "
        f"{first_result['llm_wall_sec']:.6f} s"
    )

    print(
        f"      Response chars: "
        f"{first_result['response_chars']}"
    )

    print_metadata(
        first_result["metadata"]
    )

    results.append(
        first_result
    )

    # --------------------------------------------------------
    # SECOND SYSTEM
    # --------------------------------------------------------

    print()
    print(
        f"2. {second_system.upper()}"
    )

    if second_system == "baseline":
        second_result = run_baseline()
    else:
        second_result = run_langgraph()

    second_result["trial"] = (
        trial_number
    )

    second_result["position"] = "second"

    print(
        f"      Total: "
        f"{second_result['total_sec']:.6f} s"
    )

    print(
        f"      LLM wall: "
        f"{second_result['llm_wall_sec']:.6f} s"
    )

    print(
        f"      Response chars: "
        f"{second_result['response_chars']}"
    )

    print_metadata(
        second_result["metadata"]
    )

    results.append(
        second_result
    )


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 80)
print("STEP 14 SUMMARY")
print("=" * 80)

for system in [
    "baseline",
    "langgraph",
]:

    system_results = [
        r for r in results
        if r["system"] == system
    ]

    runtimes = [
        r["total_sec"]
        for r in system_results
    ]

    llm_times = [
        r["llm_wall_sec"]
        for r in system_results
    ]

    mean_runtime = (
        sum(runtimes)
        / len(runtimes)
    )

    mean_llm = (
        sum(llm_times)
        / len(llm_times)
    )

    if len(runtimes) > 1:

        variance = sum(
            (
                x - mean_runtime
            ) ** 2
            for x in runtimes
        ) / (
            len(runtimes) - 1
        )

        stddev = variance ** 0.5

    else:

        stddev = 0.0

    print()
    print(
        system.upper()
    )

    print(
        f"Runs:             "
        f"{len(runtimes)}"
    )

    print(
        f"Mean total:       "
        f"{mean_runtime:.6f} s"
    )

    print(
        f"Std deviation:    "
        f"{stddev:.6f} s"
    )

    print(
        f"Min:              "
        f"{min(runtimes):.6f} s"
    )

    print(
        f"Max:              "
        f"{max(runtimes):.6f} s"
    )

    print(
        f"Mean LLM time:    "
        f"{mean_llm:.6f} s"
    )


# ============================================================
# OVERHEAD
# ============================================================

baseline_results = [
    r for r in results
    if r["system"] == "baseline"
]

langgraph_results = [
    r for r in results
    if r["system"] == "langgraph"
]

baseline_mean = (
    sum(
        r["total_sec"]
        for r in baseline_results
    )
    /
    len(baseline_results)
)

langgraph_mean = (
    sum(
        r["total_sec"]
        for r in langgraph_results
    )
    /
    len(langgraph_results)
)

overhead = (
    (
        langgraph_mean
        -
        baseline_mean
    )
    /
    baseline_mean
) * 100

print()
print("=" * 80)
print("OVERHEAD")
print("=" * 80)

print(
    f"Baseline mean:   "
    f"{baseline_mean:.6f} s"
)

print(
    f"LangGraph mean:   "
    f"{langgraph_mean:.6f} s"
)

print(
    f"LangGraph overhead: "
    f"{overhead:+.2f}%"
)


# ============================================================
# ORDER EFFECT
# ============================================================

print()
print("=" * 80)
print("ORDER EFFECT")
print("=" * 80)

for position in [
    "first",
    "second",
]:

    print()
    print(
        f"{position.upper()} POSITION"
    )

    for system in [
        "baseline",
        "langgraph",
    ]:

        subset = [
            r for r in results
            if (
                r["system"] == system
                and
                r["position"] == position
            )
        ]

        if not subset:
            continue

        mean = (
            sum(
                r["total_sec"]
                for r in subset
            )
            /
            len(subset)
        )

        print(
            f"{system}: "
            f"{mean:.6f} s"
        )


# ============================================================
# SAVE RAW RESULTS
# ============================================================

output_dir = (
    ROOT.parent.parent
    /
    "week4_investigation"
    /
    "results"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

output_file = (
    output_dir
    /
    "step14_randomized_comparison.json"
)

with open(
    output_file,
    "w"
) as f:

    json.dump(
        {
            "model": MODEL,
            "seed": SEED,
            "temperature": TEMPERATURE,
            "num_predict": NUM_PREDICT,
            "top_p": TOP_P,
            "top_k": TOP_K,
            "repeat_penalty":
                REPEAT_PENALTY,
            "keep_alive":
                KEEP_ALIVE,
            "random_seed":
                RANDOM_SEED,
            "execution_orders":
                orders,
            "results":
                results,
            "baseline_mean_sec":
                baseline_mean,
            "langgraph_mean_sec":
                langgraph_mean,
            "langgraph_overhead_percent":
                overhead,
        },
        f,
        indent=2,
    )

print()
print(
    f"Raw results saved to:"
)
print(output_file)

print()
print("=" * 80)
print("STEP 14 COMPLETE")
print("=" * 80)
