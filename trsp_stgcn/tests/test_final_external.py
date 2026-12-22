"""Tests for train_final.py, src/external_stats.py and eval_external.py (synthetic data only)."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import eval_external as ev                    # noqa: E402
import run_loso                               # noqa: E402
import train_final as tf                      # noqa: E402
from src import external_stats as es          # noqa: E402


# ── statistics ────────────────────────────────────────────────────────────────
def test_auc_matches_mannwhitney_and_handles_ties():
    assert es.auc([3, 4], [1, 2]) == 1.0
    assert es.auc([1, 1], [1, 1]) == 0.5
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.5, 1, 30).round(1), rng.normal(0, 1, 20).round(1)
    assert es.auc(a, b) == pytest.approx(stats.mannwhitneyu(a, b).statistic / 600)
    assert np.isnan(es.auc([], [1]))


def test_spearman_matches_scipy():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=25).round(1), rng.normal(size=25).round(1)
    assert es.spearman(x, y) == pytest.approx(stats.spearmanr(x, y).statistic)


def test_holm():
    assert es.holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert es.holm([np.nan, 0.01]).tolist() == pytest.approx([1.0, 0.02])


def reps(effect, offset=5.0, seed=0):
    """8 patients x 2 gestures; patients differ a lot in level AND in error rate."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(8):
        for g in range(2):
            for _ in range(20):
                bad = int(rng.random() < 0.1 + 0.1 * p)
                rows.append({"subject": f"P{p}", "gesture": g, "incorrect": bad,
                             "score": offset * p + effect * bad + rng.normal()})
    return pd.DataFrame(rows)


def test_stratified_auc_ignores_differences_between_patients():
    d = reps(effect=0.0)
    assert es.auc(d.score[d.incorrect == 1], d.score[d.incorrect == 0]) > 0.7   # confounded
    a, ci, p, n, k = es.stratified_auc_test(d, "score", 500, 1000, np.random.default_rng(0))
    assert 0.4 < a < 0.6 and p > 0.05 and ci[0] < 0.5 < ci[1]


def test_stratified_auc_finds_a_real_effect():
    a, ci, p, _, k = es.stratified_auc_test(reps(effect=1.5), "score", 500, 1000,
                                            np.random.default_rng(0))
    assert a > 0.75 and p < 0.01 and ci[0] > 0.5 and k == 8


def test_stratified_auc_by_hand():
    #  cell A: 3 vs 1,2 -> 2/2;  cell B: 1 vs 5 -> 0/1;  cell C: one class only, ignored
    a, parts = es.stratified_auc([3, 1, 2, 1, 5, 9], [1, 0, 0, 1, 0, 1], list("AAABBC"))
    assert a == pytest.approx(2 / 3) and set(parts) == {"A", "B"}


def kimore_recordings(effect, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g, n, sev in (("Expert", 17, 0), ("NotExpert", 27, .1), ("Stroke", 10, 1.),
                      ("Parkinson", 16, .7), ("BackPain", 8, .4)):
        for i in range(n):
            s = sev + rng.normal(0, .1)
            for ex in range(1, 6):
                for take in range(2 if (g, i, ex) == ("NotExpert", 0, 1) else 1):
                    rows.append({"subject": f"{g}{i}", "exercise": ex, "exercise_name": f"Ex{ex}",
                                 "group": g, "patient": int(g in es.GROUPS_PATIENT), "take": take,
                                 "TS": 50 - 25 * s, "PO": 15 - 7 * s, "CF": 35 - 17 * s,
                                 "score": effect * s + rng.normal(0, .2),
                                 "p_TrunkRotation": .6 if ex == 3 else .1,
                                 "p_TrunkLean": .1})
    return pd.DataFrame(rows)


def test_analyse_kimore_signs_and_takes():
    cols = ["score", "p_TrunkRotation", "p_TrunkLean"]
    tab = es.kimore_subject_table(kimore_recordings(1.0), cols)
    assert len(tab) == 78 * 5                       # the repeated take is averaged
    rows = {r["id"]: r for r in es.analyse_kimore(tab, n_boot=100) if r["id"]}
    assert set(rows) == {"K1", "K2"}
    assert rows["K1"]["estimate"] < -0.5 and rows["K1"]["p"] < 0.001 and rows["K1"]["n"] == "78"
    assert rows["K2"]["estimate"] > 0.9 and rows["K2"]["n"] == "10 vs 44"
    m = es.kimore_movement_check(tab)
    assert m[0]["share_of_people_higher"] == 1.0 and m[1]["share_of_people_higher"] == 0.0


def test_missing_scores_and_constant_model_do_not_crash():
    rec = kimore_recordings(1.0)
    rec.loc[rec.subject == "Expert0", ["TS", "PO", "CF"]] = np.nan
    rec["score"] = 0.5
    tab = es.kimore_subject_table(rec, ["score"])
    k1 = es.analyse_kimore(tab, n_boot=10)[0]
    assert k1["n"] == "77" and np.isnan(k1["estimate"])


def test_wrong_direction_is_not_called_support():
    def r(est, p, exp="> 0.5"):
        return next(pd.DataFrame([{"estimate": est, "p_holm": p, "expected": exp}]).itertuples())
    assert ev.verdict(r(0.8, 0.01)) == "supported"
    assert "WRONG" in ev.verdict(r(0.2, 0.01))
    assert "WRONG" in ev.verdict(r(0.4, 0.01, "< 0"))
    assert ev.verdict(r(0.6, 0.3)).startswith("not shown")


# ── training length rule ──────────────────────────────────────────────────────
def loso_summary(n_seeds=5, **kw):
    ep = {"H01": 10, "H02": 30, "P01": 50}
    return {"name": "t", "n_seeds": n_seeds, "model_selection": "val",
            "per_seed": [{"selected_epochs": ep}] * n_seeds, **kw}


def test_epochs_from_loso():
    assert tf.epochs_from_loso(loso_summary(), "t", 5)[0] == 30
    for bad in (loso_summary(1), loso_summary(name="x"),
                loso_summary(model_selection="test_f1_legacy")):
        with pytest.raises(ValueError):
            tf.epochs_from_loso(bad, "t", 5)


# ── training and end to end ───────────────────────────────────────────────────
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Tiny TRSP-like data, a config, and external folders in prepare_external's format."""
    d = tmp_path_factory.mktemp("tiny")
    rng = np.random.default_rng(0)

    def skel(n):
        base = rng.normal(0, 0.3, (25, 3))
        base[0], base[20] = 0, [0, 1.2, 0]
        return (base + rng.normal(0, 0.02, (n, 64, 25, 3))).astype(np.float32)

    def x9(n):
        return np.concatenate([skel(n), np.zeros((n, 64, 25, 6), np.float32)], -1)

    (d / "trsp").mkdir()
    np.save(d / "trsp/X_9d.npy", x9(32))
    np.save(d / "trsp/y.npy", np.tile([0, 1, 2, 3], 8))
    np.save(d / "trsp/subjects.npy", np.repeat(["H01", "H02", "P01", "P02"], 8))
    cfg = {"name": "t", "model": "msgcn", "streams": ["joint", "bone"], "epochs": 6,
           "batch_size": 8, "seeds": [0], "eval_every": 1}
    (d / "cfg.json").write_text(json.dumps(cfg))

    def ext(name, recs):
        (d / name).mkdir()
        r = pd.DataFrame(recs).assign(rec_id=range(len(recs)))
        w = r.loc[r.index.repeat(2)].assign(padded=False)
        np.save(d / name / "X_9d.npy", x9(len(w)))
        w.to_csv(d / name / "windows.csv", index=False)
        r.to_csv(d / name / "recordings.csv", index=False)

    ext("kimore", [{"subject": f"{g}{i}", "exercise": ex, "exercise_name": f"Ex{ex}", "group": g,
                    "patient": int(g == "Stroke"), "TS": 40 + i, "PO": 10 + i, "CF": 30 - i}
                   for g in ("Expert", "Stroke") for i in range(4) for ex in (1, 2, 3)])
    ext("irds", [{"subject": f"{g}{i}", "group": g, "gesture": 0, "gesture_name": "G",
                  "rep": k, "incorrect": k % 2}
                 for g in ("patient", "healthy") for i in range(3) for k in range(4)])
    return d


def run(script, *args):
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    return subprocess.run([sys.executable, os.path.join(ROOT, script), *map(str, args)],
                          capture_output=True, text=True, env=env)


def test_stop_epoch_equals_the_loso_state_at_that_epoch(tiny):
    """Stopping at epoch 2 of a 6-epoch schedule = the full run's weights after epoch 2."""
    import torch
    # dropout off: validation passes draw from torch's global RNG, so with dropout
    # the two runs would see different masks (not a schedule difference)
    cfg = {**run_loso.DEFAULTS, **json.loads((tiny / "cfg.json").read_text()), "dropout": 0.0}
    X, y, _ = run_loso.load_data(str(tiny / "trsp"), "9d", cfg)
    dev, got = torch.device("cpu"), {}

    def keep(k):
        return lambda m: got.update({k: {n: v.clone() for n, v in m.state_dict().items()}})

    run_loso.train_fold(X, y, X, y, {**cfg, "model_selection": "last"}, dev, 7,
                        stop_epoch=2, on_trained=keep("stop"))
    # val selection with a validation set the metric can only like at epoch 2
    real, calls = run_loso.f1_score, []
    try:
        run_loso.f1_score = lambda *a, **k: (calls.append(1), float(len(calls) == 2))[1]
        _, _, _, best = run_loso.train_fold(X, y, X, y, {**cfg, "model_selection": "val"}, dev, 7,
                                            X, y, on_trained=keep("val"))
    finally:
        run_loso.f1_score = real
    assert best == 2
    assert all(torch.allclose(got["stop"][k], got["val"][k]) for k in got["stop"])
    with pytest.raises(ValueError):
        run_loso.train_fold(X, y, X, y, {**cfg, "model_selection": "val"}, dev, 7, X, y,
                            stop_epoch=2)


def test_end_to_end(tiny):
    train = ("train_final.py", "--config", tiny / "cfg.json", "--data-dir", tiny / "trsp",
             "--out", tiny / "final", "--seeds", 0, 1)
    (tiny / "s1.json").write_text(json.dumps(loso_summary(1)))
    r = run(*train, "--loso-summary", tiny / "s1.json")
    assert r.returncode != 0 and "Wait for the LOSO run" in r.stderr
    r = run(*train, "--stop-epoch", 2)
    assert r.returncode == 0, r.stderr
    r = run(*train, "--stop-epoch", 2)
    assert r.stdout.count("done, skipping") == 2
    r = run(*train, "--stop-epoch", 3)              # other settings: refuse to mix
    assert r.returncode != 0 and "other settings" in r.stderr

    out = tiny / "res"
    r = run("eval_external.py", "--model-dir", tiny / "final/t", "--kimore", tiny / "kimore",
            "--irds", tiny / "irds", "--out", out, "--n-boot", 50)
    assert r.returncode == 0, r.stderr
    t = pd.read_csv(out / "tests.csv")
    assert t[t.role == "primary"]["id"].tolist() == ["K1", "K2", "I1"]
    has = t.dropna(subset=["estimate"])
    assert len(has) >= 15 and (has.seed_min <= has.seed_max).all()
    rec = pd.read_csv(out / "kimore_recordings.csv")
    assert len(rec) == 24 and np.allclose(rec.score, rec[["score_seed0", "score_seed1"]].mean(axis=1))
    assert "Primary tests" in (out / "summary.md").read_text(encoding="utf-8")

    os.remove(tiny / "final/t/seed_1.pt")
    r = run("eval_external.py", "--model-dir", tiny / "final/t", "--irds", tiny / "irds",
            "--out", out)
    assert r.returncode != 0 and "not trained yet" in r.stderr


def test_eval_probabilities_equal_run_loso_predict(tiny):
    """The external path must feed the model exactly as training did."""
    import torch
    from torch.utils.data import DataLoader
    cfg = {**run_loso.DEFAULTS, **json.loads((tiny / "cfg.json").read_text())}
    X, y, _ = run_loso.load_data(str(tiny / "trsp"), "9d", cfg)
    torch.manual_seed(0)
    m = run_loso.build_model(cfg, 3).eval()
    a, _ = run_loso.predict(m, DataLoader(run_loso.RehabDataset(X, y), batch_size=8),
                            torch.device("cpu"), False)
    assert np.allclose(a, ev.predict_windows({0: m}, X, torch.device("cpu"))[0], atol=1e-5)
