
from pathlib import Path
import tempfile
import time

from openhands.sdk import LLM, Agent, Conversation, Tool
from openhands.tools.file_editor import FileEditorTool


# Create an isolated test directory
runs = Path("runs").resolve()
runs.mkdir(exist_ok=True)

workspace = Path(
    tempfile.mkdtemp(prefix="binary-search-", dir=runs)
)

print(f"Workspace: {workspace}")

# Plant a deliberately broken implementation
(workspace / "search.py").write_text(
    """def binary_search(arr, target):
    left = 0
    right = len(arr) - 1

    while left < right:
        mid = (left + right) // 2

        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1
"""
)

llm = LLM(
    model="openai/qwen4-35b-a3b",
    base_url="http://127.0.0.1:8080/v1",
    api_key="local",
    native_tool_calling=True,
    reasoning_effort="none",
    max_output_tokens=512,
)

agent = Agent(
    llm=llm,
    tools=[Tool(name=FileEditorTool.name)],
)

conversation = Conversation(
    agent=agent,
    workspace=str(workspace),
    max_iteration_per_run=8,
)

conversation.send_message(
    """
    There is a buggy binary search implementation in search.py.

    Fix the implementation so that it:
    - Finds the target in a sorted ascending list.
    - Returns the first occurrence if duplicates exist.
    - Returns -1 if the target does not exist.
    - Handles empty and single-element lists.
    - Runs in O(log n) time.
    - Preserves the existing function signature.

    Inspect the existing code, make the necessary changes,
    and explain what you fixed.
    """
)

start = time.perf_counter()
conversation.run()
(runs / "latest-binary-search.txt").write_text(
    str(workspace) + "\n"
)
elapsed = time.perf_counter() - start

print(f"\nTotal agent execution time: {elapsed:.2f}s")
print("\nFinal implementation:")
print((workspace / "search.py").read_text())
