def is_internal_control_message(message: dict) -> bool:
    """Return True for framework-only control messages that providers must never see."""
    return message.get("role") == "exit"


def strip_message_metadata(message: dict) -> dict:
    """Drop local-only metadata fields before sending a message to a provider API."""
    return {k: v for k, v in message.items() if k != "extra"}

