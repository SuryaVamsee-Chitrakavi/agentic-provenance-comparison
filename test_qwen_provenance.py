from pathlib import Path

from flowcept import Flowcept
from flowcept.instrumentation.flowcept_agent_task import FlowceptLLM
from langchain_ollama import ChatOllama


MODEL = "qwen2.5-coder:3b"
AGENT_ID = "week3-qwen-agent"


def main():
    raw_llm = ChatOllama(
        model=MODEL,
        temperature=0
    )

    tracked_llm = FlowceptLLM(
        raw_llm,
        agent_id=AGENT_ID
    )

    response = tracked_llm.invoke(
        "Reply exactly with: PROV-AGENT TRACKING WORKS"
    )

    print("\nQwen response:")
    print(response)


if __name__ == "__main__":
    flowcept = Flowcept(
        start_persistence=False,
        save_workflow=True,
        workflow_name="Week3 Qwen Provenance Test",
        campaign_id="CS595-WEEK3"
    ).start()

    try:
        main()
    finally:
        flowcept.stop()

    buffer_files = list(
        Path(".").glob("flowcept_buffer*.jsonl")
    )

    latest_file = max(
        buffer_files,
        key=lambda p: p.stat().st_mtime
    )

    print("\nProvenance file:")
    print(latest_file)

    records = Flowcept.read_buffer_file(
        file_path=str(latest_file)
    )

    print("\nNumber of provenance records:")
    print(len(records))

    print("\nCaptured activities:")
    for record in records:
        print(
            "activity_id =", record.get("activity_id"),
            "| subtype =", record.get("subtype"),
            "| agent_id =", record.get("agent_id")
        )
