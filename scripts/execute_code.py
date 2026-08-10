import os

try:
    import docker
except ImportError:  # pragma: no cover - optional dependency
    docker = None


def _workspace_folder() -> str:
    try:
        from config import Config

        return getattr(Config(), "workspace_dir", None) or "auto_gpt_workspace"
    except Exception:  # noqa: BLE001
        return "auto_gpt_workspace"


def execute_python_file(file):
    """Execute a Python file in a Docker container and return the output"""
    if docker is None:
        return (
            "Error: docker package is not installed. "
            "Install docker SDK for Python to enable execute_python_file."
        )

    workspace_folder = _workspace_folder()

    print(f"Executing file '{file}' in workspace '{workspace_folder}'")

    if not file.endswith(".py"):
        return "Error: Invalid file type. Only .py files are allowed."

    file_path = os.path.join(workspace_folder, file)

    if not os.path.isfile(file_path):
        return f"Error: File '{file}' does not exist."

    try:
        client = docker.from_env()

        container = client.containers.run(
            "python:3.10",
            f"python {file}",
            volumes={
                os.path.abspath(workspace_folder): {
                    "bind": "/workspace",
                    "mode": "ro",
                }
            },
            working_dir="/workspace",
            stderr=True,
            stdout=True,
            detach=True,
        )

        container.wait()
        logs = container.logs().decode("utf-8")
        container.remove()
        return logs

    except Exception as e:
        return f"Error: {str(e)}"
