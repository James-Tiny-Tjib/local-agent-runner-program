
from importlib.metadata import version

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

    result = workspace.execute_command(
        "hostname && pwd && python3 --version"
    )

    print("Sandbox information:")
    print(result.stdout)
    print("Exit code:", result.exit_code)

    result = workspace.execute_command(
        "python3 -c 'import urllib.request; "
        'print(urllib.request.urlopen('
        '"http://llama-server:8080/health", '
        "timeout=10).read().decode())'"
    )

    print("\nInference connectivity:")
    print(result.stdout)
    print(result.stderr)
    print("Exit code:", result.exit_code)

    input("\nPress Enter to destroy the sandbox...")
