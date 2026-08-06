from config import Config
from llm_utils import create_chat_completion

cfg = Config()


def call_ai_function(function, args, description, model=None):
    """Call an AI function using the configured local backend."""
    if model is None:
        model = cfg.smart_llm_model
    # For each arg, if any are None, convert to "None":
    args = [str(arg) if arg is not None else "None" for arg in args]
    # parse args to comma separated string
    args = ", ".join(args)
    messages = [
        {
            "role": "system",
            "content": (
                f"You are now the following python function: "
                f"```# {description}\n{function}```\n\n"
                "Only respond with your `return` value."
            ),
        },
        {"role": "user", "content": args},
    ]

    response = create_chat_completion(
        model=model,
        messages=messages,
        temperature=0,
        force_json=False,
    )
    return response
