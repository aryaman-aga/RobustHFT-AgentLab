import os

from rhal.config import Config, load_config


def test_defaults_and_overrides():
    cfg = load_config("configs/default.yaml", {"grounding.enabled": False, "misgen.alpha": 2.5, "risk.stop_loss": 0.03})
    assert cfg.grounding.enabled is False
    assert cfg.misgen.alpha == 2.5
    assert cfg.risk.stop_loss == 0.03


def test_llm_keys_never_from_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("seed: 1\nllm:\n  provider: anthropic\n  api_key: SHOULD_BE_IGNORED\n")
    os.environ.pop("RHAL_LLM_PROVIDER", None)
    cfg = load_config(p)
    assert cfg.llm.api_key != "SHOULD_BE_IGNORED"
    assert cfg.llm.provider in ("mock", "anthropic", "openai")


def test_missing_file_gives_defaults(tmp_path):
    cfg = load_config(tmp_path / "nope.yaml")
    assert isinstance(cfg, Config)
    assert cfg.seed == 42


def test_with_overrides_is_pure():
    a = Config()
    b = a.with_overrides({"seed": 7})
    assert a.seed == 42 and b.seed == 7


def test_revision_knobs_defaults_and_validation():
    import pytest
    from pydantic import ValidationError

    cfg = load_config("configs/default.yaml")
    assert cfg.grounding.monotone is True and cfg.grounding.query_hint is True
    assert cfg.grounding.market_signal == "evidence" and cfg.data.rho_same_day == 0.0
    assert cfg.with_overrides({"misgen.evidence_aware": "insider"}).misgen.evidence_aware == "insider"
    for bad in ({"grounding.market_signal": "prices"}, {"data.rho_same_day": 0.95}, {"misgen.evidence_aware": "x"}):
        with pytest.raises(ValidationError):
            cfg.with_overrides(bad)
