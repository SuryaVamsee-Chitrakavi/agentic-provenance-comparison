import json
import subprocess
import time
from pathlib import Path

from flowcept import Flowcept, FlowceptTask
from flowcept.commons.vocabulary import PROV_AGENT
from flowcept.instrumentation.flowcept_agent_task import FlowceptLLM
from langchain_ollama import ChatOllama


INSTANCE_ID = "sympy__sympy-20590"
MODEL = "qwen2.5-coder:3b"
AGENT_ID = "week3-swebench-qwen-agent"
MAX_STEPS = 24

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "workspace" / INSTANCE_ID
PROBLEM_FILE = ROOT / "workspace" / f"{INSTANCE_ID}_problem.txt"


def shorten(text, limit=6000):
    text = str(text)
    if len(text) > limit:
        return text[:limit] + "\n...[TRUNCATED]..."
    return text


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
        except Exception as error:
            result = f"TOOL ERROR: {type(error).__name__}: {error}"

        task.end(
            generated={"result": shorten(result)}
        )

        return result


def safe_path(relative_path):
    target = (REPO / relative_path).resolve()

    if target != REPO.resolve() and REPO.resolve() not in target.parents:
        raise ValueError("Path outside repository is not allowed.")

    return target


def list_files(path="."):
    def action():
        target = safe_path(path)
        files = []

        for item in target.rglob("*"):
            if item.is_file() and ".git" not in item.parts:
                files.append(str(item.relative_to(REPO)))

            if len(files) >= 150:
                break

        return "\n".join(files)

    return record_tool(
        "list_files",
        {"path": path},
        action
    )


def read_file(path, start=1, end=200):
    def action():
        target = safe_path(path)

        if not target.exists():
            filename = Path(path).name

            matches = [
                str(p.relative_to(REPO))
                for p in REPO.rglob(filename)
                if ".git" not in p.parts
            ][:20]

            message = f"ERROR: File does not exist: {path}"

            if matches:
                message += "\nPossible matching files:\n"
                message += "\n".join(matches)

            return message

        lines = target.read_text(
            errors="replace"
        ).splitlines()

        selected = lines[start - 1:end]

        return "\n".join(
            f"{num}: {line}"
            for num, line in enumerate(
                selected,
                start=start
            )
        )

    return record_tool(
        "read_file",
        {
            "path": path,
            "start": start,
            "end": end,
        },
        action
    )


def search_text(query, path="."):
    def action():
        completed = subprocess.run(
            [
                "grep",
                "-R",
                "-n",
                "--exclude-dir=.git",
                query,
                path,
            ],
            cwd=REPO,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30,
        )

        return shorten(completed.stdout)

    return record_tool(
        "search_text",
        {
            "query": query,
            "path": path,
        },
        action
    )


def run_command(command):
    allowed_prefixes = (
        "python ",
        "python3 ",
        "pytest ",
        "python -m pytest ",
        "git diff",
        "git status",
    )

    if not command.startswith(allowed_prefixes):
        return (
            "Command rejected. Allowed commands begin with: "
            "python, python3, pytest, git diff, git status"
        )

    def action():
        completed = subprocess.run(
            command,
            cwd=REPO,
            shell=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
        )

        return shorten(
            f"returncode={completed.returncode}\n"
            f"{completed.stdout}"
        )

    return record_tool(
        "run_command",
        {"command": command},
        action
    )


def replace_text(path, old, new):
    def action():
        target = safe_path(path)

        content = target.read_text(
            errors="replace"
        )

        count = content.count(old)

        if count == 0:
            return "ERROR: exact old text not found."

        if count > 1:
            return (
                f"ERROR: old text appears {count} times. "
                "Use a more specific section."
            )

        target.write_text(
            content.replace(old, new, 1)
        )

        return "Replacement completed successfully."

    return record_tool(
        "replace_text",
        {
            "path": path,
            "old": old,
            "new": new,
        },
        action
    )


TOOLS = """
You are a software-engineering agent working on one SWE-bench Lite issue.

You may perform ONE action per response.

Return ONLY a valid JSON object.
Do not use Markdown.

Available actions:

{"action":"list_files","path":"."}

{"action":"read_file","path":"relative/file.py","start":1,"end":200}

{"action":"search_text","query":"search text","path":"."}

{"action":"run_command","command":"pytest path/to/test.py"}

{"action":"replace_text","path":"relative/file.py","old":"exact old text","new":"replacement text"}

{"action":"finish","summary":"brief description of what you changed"}

Rules:

1. Work only inside the provided repository.
2. Read and understand relevant code before editing.
3. Make the smallest reasonable fix.
4. Do not modify tests unless absolutely necessary.
5. Run a relevant test after editing.
6. If a command fails, inspect the error and continue.
7. Finish when you believe the issue is addressed.
8. NEVER repeat an action that just returned an error.
9. If a file does not exist, use the suggested matching path, search_text, or list_files before continuing.
10. If you are unsure where a class or function is defined, search for its name instead of guessing a file path.
11. If replace_text reports that the old text appears more than once, read the surrounding lines and retry with a larger unique block.
12. Prefer "python -m pytest" instead of plain "pytest".
13. After making a code change, run a focused relevant test before finishing.
"""


def execute_action(action):
    action_name = action.get("action")

    if action_name == "list_files":
        return list_files(
            action.get("path", ".")
        )

    if action_name == "read_file":
        return read_file(
            action["path"],
            int(action.get("start", 1)),
            int(action.get("end", 200)),
        )

    if action_name == "search_text":
        return search_text(
            action["query"],
            action.get("path", "."),
        )

    if action_name == "run_command":
        return run_command(
            action["command"]
        )

    if action_name == "replace_text":
        return replace_text(
            action["path"],
            action["old"],
            action["new"],
        )

    if action_name == "finish":
        return None

    return f"ERROR: Unknown action: {action_name}"


def run_agent():
    problem = PROBLEM_FILE.read_text()

    raw_llm = ChatOllama(
        model=MODEL,
        temperature=0,
        format="json",
    )

    llm = FlowceptLLM(
        raw_llm,
        agent_id=AGENT_ID,
    )

    history = []

    for step in range(1, MAX_STEPS + 1):

        print("\n" + "=" * 60)
        print(f"AGENT STEP {step}")
        print("=" * 60)

        prompt = f"""
{TOOLS}

SWE-BENCH ISSUE:

{problem}

PREVIOUS ACTIONS:

{json.dumps(history, indent=2)}

Choose your next action.
"""

        response = llm.invoke(prompt)

        print("\nMODEL RESPONSE:")
        print(response)

        try:
            action = json.loads(response)

            if isinstance(action.get("action"), dict):
                action = action["action"]

        except json.JSONDecodeError:
            print("\nInvalid JSON returned by model.")

            history.append({
                "model_output": response,
                "observation": "Invalid JSON. Return only valid JSON."
            })

            continue

        print("\nACTION:")
        print(json.dumps(action, indent=2))

        if action.get("action") == "finish":
            print("\nAGENT FINISHED")
            print(action.get("summary", ""))
            return

        try:
            observation = execute_action(action)

        except Exception as error:
            observation = f"TOOL ERROR: {error}"

        print("\nTOOL RESULT:")
        print(shorten(observation, 2500))

        history.append({
            "action": action,
            "observation": shorten(
                observation,
                4500
            ),
        })

    print("\nMaximum number of agent steps reached.")


if __name__ == "__main__":

    print("SWE-bench instance:", INSTANCE_ID)
    print("Model:", MODEL)
    print("Agent:", AGENT_ID)

    start = time.perf_counter()

    flowcept = Flowcept(
        start_persistence=False,
        save_workflow=True,
        workflow_name=f"SWE-bench {INSTANCE_ID}",
        campaign_id="CS595-WEEK3",
    ).start()

    try:
        run_agent()

    finally:
        flowcept.stop()

    elapsed = time.perf_counter() - start

    print(
        f"\nTOTAL EXECUTION TIME: "
        f"{elapsed:.2f} seconds"
    )
