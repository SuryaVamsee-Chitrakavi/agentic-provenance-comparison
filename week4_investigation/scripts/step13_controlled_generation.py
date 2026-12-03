import os
import sys
import time
import subprocess
from pathlib import Path

from langchain_ollama import ChatOllama

MODEL = "llama3.2:3b"
SEED = 42
NUM_PREDICT = 128
TEMPERATURE = 0
TOP_P = 1.0
TOP_K = 40
REPEAT_PENALTY = 1.0

ROOT = Path(__file__).resolve().parents[2] / "week4" / "workload"

SYSTEM = os.getenv("SYSTEM", "baseline")
RUN_ID = os.getenv("RUN_ID", "1")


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


def run_llm(prompt):

    llm = ChatOllama(
        model=MODEL,
        temperature=TEMPERATURE,
        seed=SEED,
        num_predict=NUM_PREDICT,
        top_p=TOP_P,
        top_k=TOP_K,
        repeat_penalty=REPEAT_PENALTY,
    )

    start = time.perf_counter()

    response = llm.invoke(prompt)

    wall_time = time.perf_counter() - start

    return response, wall_time


print("=" * 75)
print("STEP 13 — CONTROLLED GENERATION AUDIT")
print("=" * 75)

print(f"System:          {SYSTEM}")
print(f"Run ID:          {RUN_ID}")
print(f"Model:           {MODEL}")
print(f"Temperature:     {TEMPERATURE}")
print(f"Seed:            {SEED}")
print(f"num_predict:     {NUM_PREDICT}")
print(f"top_p:           {TOP_P}")
print(f"top_k:           {TOP_K}")
print(f"repeat_penalty:  {REPEAT_PENALTY}")

# ---------------------------------------------------------
# WORKLOAD
# ---------------------------------------------------------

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

prompt = make_prompt(
    source,
    readme,
    test_result,
)

print()
print("5. LLM INVOCATION")

response, wall_time = run_llm(prompt)

print()
print("=" * 75)
print("RESULT")
print("=" * 75)

print(f"LLM wall time: {wall_time:.6f} s")
print(f"Response length: {len(response.content)} characters")

print()
print("===== RESPONSE =====")
print(response.content)

metadata = getattr(response, "response_metadata", {})

print()
print("===== OLLAMA METADATA =====")

for key, value in metadata.items():
    print(f"{key}: {value}")

print()
print("===== TIMING BREAKDOWN =====")

for key in [
    "total_duration",
    "load_duration",
    "prompt_eval_duration",
    "eval_duration",
    "prompt_eval_count",
    "eval_count",
]:

    value = metadata.get(key, "NOT_AVAILABLE")

    if isinstance(value, (int, float)) and key.endswith("_duration"):

        seconds = value / 1_000_000_000

        print(
            f"{key}: "
            f"{seconds:.6f} s"
        )

    else:

        print(
            f"{key}: "
            f"{value}"
        )

eval_count = metadata.get("eval_count")

eval_duration = metadata.get("eval_duration")

if (
    isinstance(eval_count, (int, float))
    and isinstance(eval_duration, (int, float))
    and eval_duration > 0
):

    tok_per_sec = (
        eval_count /
        (eval_duration / 1_000_000_000)
    )

    print(
        f"Generation speed: "
        f"{tok_per_sec:.3f} tokens/sec"
    )

print()
print("===== OLLAMA STATE =====")
os.system("ollama ps")

print()
print("=" * 75)
print("STEP 13 COMPLETE")
print("=" * 75)
