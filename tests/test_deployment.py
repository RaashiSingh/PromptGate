
import pytest

from promptgate.deployment import is_public_demo
from promptgate.evaluation import evaluate_prompts


def test_default_local_mode(monkeypatch):
    monkeypatch.delenv(
        "PROMPTGATE_PUBLIC_DEMO",
        raising=False
    )

    assert is_public_demo() is False


@pytest.mark.parametrize(
    "value",
    [
        "true",
        "TRUE",
        "True",
        "1",
        "yes",
        "YES",
        "on",
        "ON",
        " true ",
    ],
)
def test_public_demo_enabled(monkeypatch, value):
    monkeypatch.setenv(
        "PROMPTGATE_PUBLIC_DEMO",
        value
    )

    assert is_public_demo() is True


@pytest.mark.parametrize(
    "value",
    [
        "false",
        "FALSE",
        "0",
        "no",
        "off",
        "",
        "invalid",
    ],
)
def test_public_demo_disabled(monkeypatch, value):
    monkeypatch.setenv(
        "PROMPTGATE_PUBLIC_DEMO",
        value
    )

    assert is_public_demo() is False


def test_public_mode_blocks_live_evaluation(monkeypatch):
    monkeypatch.setenv(
        "PROMPTGATE_PUBLIC_DEMO",
        "true"
    )

    def forbidden_run(*args, **kwargs):
        pytest.fail(
            "Inference must not execute in public mode."
        )

    monkeypatch.setattr(
        "promptgate.evaluation.run_suite",
        forbidden_run
    )

    with pytest.raises(
        RuntimeError,
        match="Live evaluations are disabled in public demo mode."
    ):
        evaluate_prompts(
            "Baseline prompt",
            "Candidate prompt"
        )


def test_local_mode_allows_input_validation(monkeypatch):
    monkeypatch.delenv(
        "PROMPTGATE_PUBLIC_DEMO",
        raising=False
    )

    with pytest.raises(
        ValueError,
        match="Baseline prompt cannot be empty."
    ):
        evaluate_prompts(
            "",
            "Candidate prompt"
        )
