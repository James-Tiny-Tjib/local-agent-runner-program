
from pathlib import Path
import tempfile
import time

from openhands.sdk import LLM, Agent, Conversation, Tool
from openhands.tools.file_editor import FileEditorTool


runs = Path("runs").resolve()
runs.mkdir(exist_ok=True)

workspace = Path(
    tempfile.mkdtemp(prefix="routes-", dir=runs)
)

print(f"Workspace: {workspace}")

# Module 1: Graph construction
(workspace / "graph.py").write_text(
    """def build_graph(edges):
    graph = {}

    for src, dst, weight in edges:
        graph.setdefault(src, []).append((dst, weight))
        graph.setdefault(dst, []).append((src, weight))

    return graph
"""
)

# Module 2: Shortest path algorithm
(workspace / "routes.py").write_text(
    """import heapq


def shortest_path(graph, start, goal):
    distances = {start: 0}
    paths = {start: [start]}
    queue = [(0, start)]

    while queue:
        cost, node = heapq.heappop(queue)

        if cost != distances[node]:
            continue

        if node == goal:
            return cost, paths[node]

        for neighbor, weight in graph.get(node, []):
            new_cost = cost + weight

            if neighbor not in distances:
                distances[neighbor] = new_cost
                paths[neighbor] = paths[node] + [neighbor]
                heapq.heappush(queue, (new_cost, neighbor))

    return float("inf"), []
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
    max_iteration_per_run=10,
)

conversation.send_message(
    """
    Debug this route planning repository.

    The repository contains graph.py and routes.py.
    Both modules may contain logical errors.

    Requirements:
    - Edges represent directed, nonnegative-weight connections.
    - build_graph must construct the correct adjacency list.
    - shortest_path must return (distance, path) for the
      minimum-cost route, not simply the first discovered route.
    - Unreachable destinations must return (float("inf"), []).
    - Traveling from a node to itself returns (0, [node]).
    - Preserve existing function signatures.

    Read both modules, identify the underlying bugs,
    and implement the necessary fixes.
    Explain your changes when finished.
    """
)

start = time.perf_counter()
conversation.run()
elapsed = time.perf_counter() - start

(runs / "latest-routes.txt").write_text(
    str(workspace) + "\n"
)

print(f"\nExecution time: {elapsed:.2f}s")

for file in workspace.glob("*.py"):
    print(f"\n--- {file.name} ---")
    print(file.read_text())
