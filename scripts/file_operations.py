import os
import os.path


def get_working_directory() -> str:
    """Return the configured agent workspace, creating it if needed."""
    try:
        from config import Config

        cfg = Config()
        working_directory = getattr(cfg, "workspace_dir", None) or "auto_gpt_workspace"
    except Exception:  # noqa: BLE001
        working_directory = "auto_gpt_workspace"

    if not os.path.exists(working_directory):
        os.makedirs(working_directory)
    return working_directory


# Back-compat module attribute used by older imports/tests
working_directory = "auto_gpt_workspace"


def safe_join(base, *paths):
    """Join one or more path components intelligently."""
    base_abs = os.path.abspath(base)
    new_path = os.path.join(base_abs, *paths)
    norm_new_path = os.path.normpath(new_path)

    if os.path.commonprefix([base_abs, norm_new_path]) != base_abs:
        raise ValueError("Attempted to access outside of working directory.")

    return norm_new_path


def read_file(filename):
    """Read a file and return the contents"""
    try:
        filepath = safe_join(get_working_directory(), filename)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        return content
    except Exception as e:
        return "Error: " + str(e)


def write_to_file(filename, text):
    """Write text to a file"""
    try:
        filepath = safe_join(get_working_directory(), filename)
        directory = os.path.dirname(filepath)
        if not os.path.exists(directory):
            os.makedirs(directory)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(text)
        return "File written to successfully."
    except Exception as e:
        return "Error: " + str(e)


def append_to_file(filename, text):
    """Append text to a file"""
    try:
        filepath = safe_join(get_working_directory(), filename)
        with open(filepath, "a", encoding="utf-8") as f:
            f.write(text)
        return "Text appended successfully."
    except Exception as e:
        return "Error: " + str(e)


def delete_file(filename):
    """Delete a file"""
    try:
        filepath = safe_join(get_working_directory(), filename)
        os.remove(filepath)
        return "File deleted successfully."
    except Exception as e:
        return "Error: " + str(e)


def search_files(directory):
    found_files = []
    workspace = get_working_directory()

    if directory == "" or directory == "/":
        search_directory = workspace
    else:
        search_directory = safe_join(workspace, directory)

    for root, _, files in os.walk(search_directory):
        for file in files:
            if file.startswith("."):
                continue
            relative_path = os.path.relpath(os.path.join(root, file), workspace)
            found_files.append(relative_path)

    return found_files
