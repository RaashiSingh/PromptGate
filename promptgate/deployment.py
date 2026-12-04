
import os


def is_public_demo():
    """Return whether PromptGate is running in public demo mode."""

    return os.getenv(
        "PROMPTGATE_PUBLIC_DEMO", "false"
    ).strip().lower() in {
        "true", "1", "yes", "on"
    }
