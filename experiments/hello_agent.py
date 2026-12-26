
from pathlib import Path
import tempfile

from openhands.sdk import LLM, Agent, Conversation, Tool
from openhands.tools.file_editor import FileEditorTool


# Create a disposable test workspace
runs = Path("runs").resolve()
runs.mkdir(exist_ok=True)

workspace = Path(
    tempfile.mkdtemp(prefix="hello-agent-", dir=runs)
)

print(f"Workspace: {workspace}")

# Connect to our existing local inference server
llm = LLM(
    model="openai/qwen4-35b-a3b",
    base_url="http://127.0.0.1:8080/v1",
    api_key="local",
    native_tool_calling=True,
    reasoning_effort="none",
    max_output_tokens=512,
)

# Give the agent one tool
agent = Agent(
    llm=llm,
    tools=[
        Tool(name=FileEditorTool.name),
    ],
)

# Create an agent conversation
conversation = Conversation(
    agent=agent,
    workspace=str(workspace),
    max_iteration_per_run=6,
)

# Assign a task
conversation.send_message(
    "Create a file named hello.txt in your workspace "
    "containing exactly: Hello from my local AI agent!"
)

conversation.run()

# Independently verify the result
output = workspace / "hello.txt"

if output.is_file():
    print("\nFile contents:", output.read_text())
else:
    print("\nAgent did not create the requested file.")

