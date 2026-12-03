import os
import json
import subprocess
import time
from pathlib import Path

from langfuse import get_client, observe
from langchain_ollama import ChatOllama

ROOT = Path(__file__).resolve().parents[2] / "week4" / "workload"
MODEL = os.getenv("MODEL", "qwen2.5-coder:3b")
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
        ["python", "-m", "pytest", "-q"],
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

    start = time.perf_counter()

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

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 40)
    print("LANGFUSE EXPERIMENT COMPLETE")
    print("=" * 40)
    print(f"Runtime: {elapsed:.3f} seconds")
    print("LLM calls: 1")
    print("Tool calls: 4")

    output = {
        "system": "langfuse",
        "model": MODEL,
        "runtime_sec": elapsed,
        "llm_calls": 1,
        "tool_calls": 4,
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
        / f"langfuse_{MODEL_TAG}_{RUN_ID}.json"
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(output, indent=2))

    print(f"Saved local result to: {output_file}")

    get_client().flush()


if __name__ == "__main__":
    main()
