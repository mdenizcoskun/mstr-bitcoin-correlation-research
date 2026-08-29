import pytest

from mstrbtc.cli import sec_user_agent_from_environment


def test_sec_user_agent_must_be_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(RuntimeError, match="SEC_USER_AGENT"):
        sec_user_agent_from_environment()


def test_sec_user_agent_preserves_legitimate_value(monkeypatch: pytest.MonkeyPatch) -> None:
    value = "mstr-bitcoin-correlation-research researcher@example.com"
    monkeypatch.setenv("SEC_USER_AGENT", value)
    assert sec_user_agent_from_environment() == value
