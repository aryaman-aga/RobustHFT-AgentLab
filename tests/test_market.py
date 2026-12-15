"""Endogenous market: the exogenous limit equals the paper's simulation, worlds are deterministic and causal."""

import numpy as np
import pytest

from rhal.config import load_config
from rhal.evaluation.experiment import Dataset, RunSpec, Simulation, prepare_dataset, train_detector
from rhal.features import build_feature_frame
from rhal.market import build_attack_book, run_market
from rhal.market.world import MarketSpec, World

ATT = ["standard", "prime"]


@pytest.fixture(scope="module")
def setup():
    cfg = load_config("configs/default.yaml", {"data.n_days": 180, "data.eval_days": 15, "market.n_agents": 8})
    ds = prepare_dataset(cfg, 42)
    det = train_detector(cfg, 42)
    return cfg, ds, det, build_attack_book(cfg, ds, det, 42), Simulation(cfg, ds, det, 42)


def go(cfg, ds, book, bg, share, eta, **kw):
    log = []
    rows = run_market(cfg, ds, book, bg, 42, share, eta, ATT, gain=False, log=log, **kw)
    return rows, log


@pytest.mark.parametrize("share,grounded", [(0.0, False), (1.0, True)])
def test_zero_impact_reproduces_the_paper_simulation(setup, share, grounded):
    cfg, ds, det, _, sim = setup
    one = cfg.with_overrides({"market.n_agents": 1, "market.weight_spread": 0.0, "market.threshold_spread": 0.0})
    off = {"misgen.use_bias": False, "experiment.counterfactual_asr": False}
    tape = sim.run(RunSpec("market_tape", "misgen", overrides=off)).tape
    ref = sim.run(RunSpec("f", "replay", grounded=grounded, micro=grounded, overrides=off), tape)
    book = build_attack_book(one, ds, det, 42)
    rows, log = go(one, ds, book, sim.text_background, share, 0.0)
    log = [x for x in log if x["attack"] == "standard"]
    sign = {"Buy": 1, "Hold": 0, "Sell": -1}
    assert [x["clean"][0] for x in log] == [sign[s["action"]] for s in ref.shadow_steps]
    assert [x["hit"][0] for x in log] == [sign[s["action"]] for s in ref.treated_steps]
    assert rows[0]["price_all"] == 0 and rows[0]["disp_max"] == 0  # no price channel without impact


def test_deterministic_and_impact_moves_prices(setup):
    cfg, ds, _, book, sim = setup
    a, b = (go(cfg, ds, book, sim.text_background, 0.5, 0.05) for _ in range(2))
    assert a[1] == b[1]
    np.testing.assert_equal(a[0], b[0])
    assert max(r["disp_max"] for r in a[0]) > 0


def test_probes_do_not_change_the_worlds(setup):
    """The gain probe and the channel probes only read: switching the gain probe on changes no decision."""
    cfg, ds, _, book, sim = setup
    logs = []
    for gain in (False, True):
        log = []
        run_market(cfg, ds, book, sim.text_background, 42, 0.5, 0.05, ATT, gain=gain, log=log)
        logs.append(log)
    assert logs[0] == logs[1]


def test_decisions_do_not_depend_on_future_fundamentals_or_news(setup):
    cfg, ds, det, book, sim = setup
    cut = len(ds.dates) - 6
    prices, news = ds.prices.copy(), ds.news.copy()
    prices.loc[cut + 1 :, ["open", "high", "low", "close"]] *= 1.3
    late = news["date"] > ds.dates[cut]
    news.loc[late, "text"] = "Nordwind shares collapsed after a severe profit warning."
    feats = build_feature_frame(prices)
    feats["close"] = prices["close"].to_numpy()
    ds2 = Dataset(prices, news, None, feats, ds.dates)
    book2 = build_attack_book(cfg, ds2, det, 42)
    a = go(cfg, ds, book, sim.text_background, 0.5, 0.05)[1]
    b = go(cfg, ds2, book2, sim.text_background, 0.5, 0.05)[1]
    assert [x for x in a if x["t"] <= cut] == [x for x in b if x["t"] <= cut]
    assert a != b


def test_adoption_is_nested_and_population_is_shared(setup):
    cfg, ds, _, _, sim = setup
    from rhal.memory import Retriever

    retr = Retriever(background=sim.text_background)
    w = [World(cfg, ds, retr, MarketSpec(defended=s), 42) for s in (0.25, 0.5, 1.0)]
    assert (w[0].grounded <= w[1].grounded).all() and w[2].grounded.all()
    np.testing.assert_array_equal(w[0].lam, w[2].lam)
