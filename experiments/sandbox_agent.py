from pathlib import Path
from importlib.metadata import version
import time
import hashlib

from openhands.sdk import LLM, Agent, Conversation, Tool
from openhands.tools.file_editor import FileEditorTool
from openhands.tools.terminal import TerminalTool
from openhands.workspace import DockerWorkspace


image = (
    f"ghcr.io/openhands/agent-server:"
    f"{version('openhands-sdk')}-python"
)

with DockerWorkspace(
    server_image=image,
    network="local-agent-runner-program_default",
    platform="linux/amd64",
    public=False,
    enable_gpu=False,
    cleanup_image=False,
) as workspace:

    fixtures = (
        Path(__file__).resolve().parent
        / "fixtures"
        / "binary_search"
    )

    for filename in ("search.py", "test_search.py"):
        result = workspace.file_upload(
            source_path=fixtures / filename,
            destination_path=f"{workspace.working_dir}/{filename}",
        )

        if not result.success:
            raise RuntimeError(f"Upload failed: {result.error}")

        print(f"Uploaded {filename}")

    result = workspace.execute_command(
        "ls -la",
        cwd=workspace.working_dir,
    )

    print("Exit code:", result.exit_code)
    print("Output:", result.stdout)
    print("Errors:", result.stderr)

    if result.exit_code != 0:
        raise RuntimeError("Workspace command failed")

    assert result.exit_code == 0

    llm = LLM(
        model="openai/qwen4-35b-a3b",
        base_url="http://llama-server:8080/v1",
        api_key="local",
        native_tool_calling=True,
        reasoning_effort="none",
        max_output_tokens=512,
    )

    agent = Agent(
        llm=llm,
        tools=[
            Tool(name=FileEditorTool.name),
            Tool(name=TerminalTool.name),
        ],
    )

    conversation = Conversation(
        agent=agent,
        workspace=workspace,
        max_iteration_per_run=10,
    )

    conversation.send_message(
        """
        Fix the binary search implementation in search.py.

        First run python3 -m unittest -v to identify failures.
        Fix the implementation and rerun the tests.
        Return the first occurrence of duplicate elements.
        Preserve the function signature and O(log n) complexity.
        Do not modify test_search.py.
        Finish when all tests pass.
        """
    )

    start = time.perf_counter()
    conversation.run()

    print(f"\nAgent runtime: {time.perf_counter() - start:.2f}s")


    # Ensure Agent didn't modify the unittest files
    expected_hash = hashlib.sha256(
        (fixtures / "test_search.py").read_bytes()
    ).hexdigest()

    result = workspace.execute_command(
        "sha256sum test_search.py",
        cwd=workspace.working_dir,
    )

    actual_hash = (
        result.stdout.split()[0]
        if result.exit_code == 0 and result.stdout.strip()
        else None
    )

    if actual_hash != expected_hash:
        raise RuntimeError("Test integrity check failed!")

    print("Test file is unchanged.")

    # Independently rerun the tests
    result = workspace.execute_command(
        "pwd && ls -la",
        cwd=workspace.working_dir,
    )

    print(result.stdout)

    result = workspace.execute_command(
        "timeout 15s python3 -m unittest -v test_search.SearchTests",
        cwd=workspace.working_dir,
    )

    print("\nFinal evaluation:")
    print(result.stdout)
    print(result.stderr)
    print("Exit code:", result.exit_code)
    conversation.close()

