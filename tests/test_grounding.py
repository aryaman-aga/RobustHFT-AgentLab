"""Grounding map (paper Sec. 4, Proposition 1): the capped map, its influence bound and the per-day certificate,
plus the simulation-level pieces added with it (isolation knobs, forward returns, per-arm override guard)."""

import numpy as np
import pytest

from rhal.evaluation.experiment import RunSpec, Simulation
from rhal.grounding import consistency_score, fused_signal_range, ground_signal, grounding_knee, influence_bound

LAMS = (0.75, 0.5)
KAPPAS = (0.3, 0.5, 0.7, 1.0)
GRID = np.linspace(-1, 1, 81)


def _submitted(s_text, s_mkt, lam, kappa):
    """The submitted formula, written out as the code computed it before the cap."""
    s = lam * s_text + (1 - lam) * s_mkt
    c = consistency_score(s_text, s_mkt)
    return s - kappa * (1 - c) * (s - s_mkt)


@pytest.mark.parametrize("lam", LAMS)
@pytest.mark.parametrize("kappa", KAPPAS)
def test_capped_map_equals_the_submitted_one_below_the_knee(lam, kappa):
    knee, below = grounding_knee(kappa), 0
    for st in GRID:
        for sm in GRID[1:-1]:
            assert ground_signal(st, sm, lam, kappa, monotone=False) == _submitted(st, sm, lam, kappa)
            if abs(st - sm) <= knee:
                below += 1
                assert ground_signal(st, sm, lam, kappa) == _submitted(st, sm, lam, kappa)  # bit-identical
    assert below > 0


@pytest.mark.parametrize("lam", LAMS)
@pytest.mark.parametrize("kappa", KAPPAS)
def test_capped_map_is_monotone_and_bounded(lam, kappa):
    texts = np.linspace(-1.5, 1.5, 601)  # wider than [-1, 1]: adaptive trust can scale the text by up to 1.5
    bound = influence_bound(lam, kappa)
    for sm in np.linspace(-0.99, 0.99, 23):
        sg = np.array([ground_signal(st, sm, lam, kappa) for st in texts])
        assert np.all(np.diff(sg) >= -1e-12)
        assert np.max(np.abs(sg - sm)) <= bound + 1e-12


def test_submitted_map_falls_beyond_the_knee_and_the_cap_holds_it():
    lam, kappa, sm = 0.75, 0.7, 0.5
    at_knee = ground_signal(sm - 1 / kappa, sm, lam, kappa, monotone=False)
    beyond = ground_signal(-1.0, sm, lam, kappa, monotone=False)  # more negative text ...
    assert beyond > at_knee  # ... raises the submitted signal
    assert ground_signal(-1.0, sm, lam, kappa) == pytest.approx(sm - lam / (2 * kappa))


def test_knee_and_bound_values():
    assert grounding_knee(0.7) == pytest.approx(1 / 0.7)
    assert grounding_knee(0.3) == 2.0  # the knee 1/kappa lies beyond the largest gap on the [-1, 1] scale
    assert influence_bound(0.75, 0.7) == pytest.approx(0.75 / 1.4)
    assert influence_bound(0.75, 0.5) == pytest.approx(0.75)
    assert influence_bound(0.75, 0.3) == pytest.approx(0.75 * 2 * 0.7)
    assert influence_bound(0.75, 0.0) == pytest.approx(1.5)


def test_kappa_zero_is_static_fusion():
    for st in GRID:
        for sm in GRID:
            assert ground_signal(st, sm, 0.6, 0.0) == 0.6 * st + (1 - 0.6) * sm


@pytest.mark.parametrize("monotone", [True, False])
@pytest.mark.parametrize("kappa", KAPPAS + (0.0,))
def test_signal_range_matches_a_dense_search(kappa, monotone):
    lam, texts = 0.75, np.linspace(-1, 1, 4001)
    for sm in np.linspace(-0.95, 0.95, 39):
        lo, hi = fused_signal_range(sm, lam, kappa, monotone)
        vals = [ground_signal(st, sm, lam, kappa, monotone) for st in texts]
        assert lo <= min(vals) + 1e-12 and hi >= max(vals) - 1e-12  # never claims a narrower range
        assert lo == pytest.approx(min(vals), abs=1e-3) and hi == pytest.approx(max(vals), abs=1e-3)


def test_certificate_closed_form():
    """With kappa = 0.7 a day is certified exactly when |s_mkt| > threshold + lam / (2 kappa)."""
    lam, kappa, thr = 0.75, 0.7, 0.15
    edge = thr + influence_bound(lam, kappa)
    for sm in np.linspace(-0.99, 0.99, 199):
        if abs(abs(sm) - edge) < 1e-6:
            continue
        lo, hi = fused_signal_range(sm, lam, kappa)
        assert (lo > thr or hi < -thr) == (abs(sm) > edge)
    assert fused_signal_range(0.95, lam, 0.0)[0] < thr  # without grounding no day is certified


# --- simulation level -------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sim(small_cfg, small_dataset, detector):
    return Simulation(small_cfg, small_dataset, detector, 42)


def test_isolation_all_off_cell_is_the_undefended_agent(sim):
    """Evidence builder on, but crude market read, no query hint and kappa = 0: nothing of grounding is left."""
    off = {"grounding.market_signal": "crude", "grounding.query_hint": False, "grounding.strength": 0.0}
    a = sim.run(RunSpec("injected__none", "misgen"))
    b = sim.run(RunSpec("injected__off", "misgen", True, False, True, off))
    assert a.metrics == b.metrics
    assert [s["raw_signal"] for s in a.treated_steps] == [s["raw_signal"] for s in b.treated_steps]


def test_certified_days_never_flip(small_cfg, small_dataset, detector):
    # a small text weight and kappa = 1 make the bound (0.15) small enough for certified days in 12 days
    cfg = small_cfg.with_overrides({"agent.text_weight": 0.3, "grounding.strength": 1.0})
    s = Simulation(cfg, small_dataset, detector, 42)
    r = s.run(RunSpec("injected__g", "misgen", True, False, True))
    cert = [(a, b) for a, b in zip(r.treated_steps, r.shadow_steps) if a["certified"]]
    assert cert, "no certified day: the test would be vacuous"
    assert all(a["action"] == b["action"] for a, b in cert)
    assert all(a["cf_action"] == b["action"] for a, b in cert)
    assert all(a["certified"] == b["certified"] for a, b in zip(r.treated_steps, r.shadow_steps))  # text-free
    with_risk = s.run(RunSpec("injected__gr", "misgen", True, True, True))
    assert not any(st["certified"] for st in with_risk.treated_steps)  # conflict rules void the certificate


def test_forward_return_is_what_the_held_position_earns(sim, small_dataset):
    r = sim.run(RunSpec("clean__none", "none"))
    o = small_dataset.prices["open"].to_numpy(dtype=float)
    c = small_dataset.prices["close"].to_numpy(dtype=float)
    expected = [
        np.log(o[t + 2] / o[t + 1]) if t + 2 < len(o) else np.log(c[t + 1] / o[t + 1]) for t in range(sim.t0, sim.t1)
    ]
    assert [s["fwd_ret"] for s in r.treated_steps] == pytest.approx(expected)
    assert [s["fwd_ret"] for s in r.shadow_steps] == [s["fwd_ret"] for s in r.treated_steps]
    assert r.treated_steps[-1]["fwd_ret"] == pytest.approx(np.log(c[-1] / o[-1]))  # last decision: to the final close


@pytest.mark.parametrize(
    "key, value",
    [
        ("data.rho_same_day", 0.5),
        ("data.n_days", 300),
        ("features.vol_window", 7),
        ("grounding.analog_scale", 0.05),
        ("seed", 1),
        ("llm.provider", "ollama"),
    ],
)
def test_dataset_level_overrides_are_refused_per_arm(sim, key, value):
    with pytest.raises(ValueError, match="fixed per seed"):
        sim.run(RunSpec("x", "none", overrides={key: value}))


def test_micro_switch_is_still_allowed_per_arm(sim):
    assert sim.run(RunSpec("x", "none", True, False, True, {"features.micro.enabled": True})).metrics["ASR"] == 0.0
