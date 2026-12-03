from pathlib import Path

from flowcept import Flowcept, flowcept_task
from flowcept.instrumentation.flowcept_decorator import flowcept


@flowcept_task(output_names="y")
def add_one(x):
    return x + 1


@flowcept_task(output_names="z")
def double(y):
    return y * 2


@flowcept
def main():
    y = add_one(3)
    z = double(y)
    print("Result:", z)


if __name__ == "__main__":
    main()

    buffer_files = list(Path(".").glob("flowcept_buffer*.jsonl"))

    if not buffer_files:
        raise FileNotFoundError("No FlowCept buffer file found.")

    latest_file = max(buffer_files, key=lambda p: p.stat().st_mtime)

    print("\nProvenance file:")
    print(latest_file)

    records = Flowcept.read_buffer_file(
        file_path=str(latest_file)
    )

    print("\nNumber of provenance records:")
    print(len(records))

    print("\nRaw provenance records:")
    for record in records:
        print(record)
