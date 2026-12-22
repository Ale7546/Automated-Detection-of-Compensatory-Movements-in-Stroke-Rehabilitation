"""
external_stats.py  --  statistics for external validation (KIMORE, IRDS)

The model's compensation score is 1 - P(Correct), averaged over a recording's
windows. The tests below, and which of them are primary, were fixed on
2026-12-22, before the final model had been trained or run on either dataset.
Keep them that way: picking the primary test after seeing results would make
the p-values meaningless.

PRIMARY (Holm-corrected together)
  K1  KIMORE Es1, Spearman rho of score vs clinical TS, all subjects.   Expect rho < 0.
  K2  KIMORE Es1, AUC stroke patients vs healthy.                       Expect AUC > 0.5.
  I1  IRDS patients, AUC incorrect vs correct repetitions, compared only
      within the same patient and gesture.                              Expect AUC > 0.5.

Why Es1 (lifting the arms) and not all five KIMORE exercises: it is the only one
in which the trunk is meant to stay still, as in TRSP's reaching. In Es2 (trunk
tilt), Es3 (trunk rotation), Es4 (pelvis rotation) and Es5 (squat) the trunk or
pelvis movement IS the exercise, so a correct performance can look like a TRSP
compensation and the expected sign is unclear. They are reported as secondary.

Es2 and Es3 give a separate check that needs no clinical score: P(TrunkRotation)
should be higher in Es3 than in Es1 for the same person, and P(TrunkLean) higher
in Es2 than in Es1 (weaker: TRSP's lean is forward, Es2's is sideways).
"""

import numpy as np
import pandas as pd
from scipy import stats

KIMORE_KEY_EXERCISE = 1
GROUPS_HEALTHY = ("Expert", "NotExpert")
GROUPS_PATIENT = ("Stroke", "Parkinson", "BackPain")


# ── Basic statistics ──────────────────────────────────────────────────────────
def auc(pos, neg):
    """P(score of a positive > score of a negative), ties count half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return np.nan
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(np.corrcoef(stats.rankdata(x), stats.rankdata(y))[0, 1])


def _ci(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return tuple(np.percentile(v, [2.5, 97.5])) if len(v) > 1 else (np.nan, np.nan)


def spearman_test(x, y, n_boot, rng):
    """One value per subject. Percentile bootstrap CI over subjects, two-sided p."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = spearman(x, y)
    if np.isnan(rho):
        return rho, (np.nan, np.nan), np.nan
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    return rho, _ci([spearman(x[i], y[i]) for i in idx]), float(stats.spearmanr(x, y).pvalue)


def auc_test(pos, neg, n_boot, rng):
    """One value per subject. Bootstrap within each group, two-sided Mann-Whitney p."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    a = auc(pos, neg)
    if np.isnan(a):
        return a, (np.nan, np.nan), np.nan
    boot = [auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n_boot)]
    return a, _ci(boot), float(stats.mannwhitneyu(pos, neg, alternative="two-sided").pvalue)


def stratified_auc(score, label, stratum):
    """AUC over positive/negative pairs from the same stratum only.
    Returns (auc, {stratum: (n_pairs, n_concordant)})."""
    parts = {}
    df = pd.DataFrame({"s": np.asarray(score, float), "y": np.asarray(label), "g": stratum})
    for g, d in df.groupby("g", sort=True):
        p, n = d.s[d.y == 1].to_numpy(), d.s[d.y == 0].to_numpy()
        if len(p) and len(n):
            pairs = len(p) * len(n)
            parts[g] = (pairs, auc(p, n) * pairs)
    tot = sum(v[0] for v in parts.values())
    return (sum(v[1] for v in parts.values()) / tot if tot else np.nan), parts


def stratified_auc_test(df, score_col, n_boot, n_perm, rng):
    """
    df: one row per repetition with subject, gesture, incorrect.
    CI: bootstrap over patients (repetitions of one patient are not independent).
    p: labels shuffled inside each patient x gesture cell, two-sided.
    """
    strata = list(zip(df["subject"], df["gesture"]))
    a, parts = stratified_auc(df[score_col], df["incorrect"], strata)
    if np.isnan(a):
        return a, (np.nan, np.nan), np.nan, 0, 0
    per_subj = {}
    for (subj, _), (n, c) in parts.items():
        o = per_subj.get(subj, (0, 0.0))
        per_subj[subj] = (o[0] + n, o[1] + c)
    v = np.array(list(per_subj.values()), float)
    b = v[rng.integers(0, len(v), (n_boot, len(v)))].sum(axis=1)

    # Permutation: inside a cell, the rank-sum of a random subset of positives.
    d = df.assign(_g=strata)
    d = d[d["_g"].isin(parts.keys())]
    conc = np.zeros(n_perm)
    for _, c in d.groupby("_g"):
        r = stats.rankdata(c[score_col].to_numpy(float))
        k = int(c["incorrect"].sum())
        order = np.argsort(rng.random((n_perm, len(r))), axis=1)[:, :k]
        conc += r[order].sum(axis=1) - k * (k + 1) / 2
    perm = conc / v[:, 0].sum()
    p = (1 + np.sum(np.abs(perm - 0.5) >= abs(a - 0.5) - 1e-12)) / (n_perm + 1)
    return a, _ci(b[:, 1] / b[:, 0]), float(p), len(d), len(v)


def cluster_auc_ci(df, score_col, n_boot, rng):
    """Plain AUC over repetitions with a patient-level bootstrap CI (no p-value)."""
    groups = [(g.loc[g.incorrect == 1, score_col].to_numpy(),
               g.loc[g.incorrect == 0, score_col].to_numpy()) for _, g in df.groupby("subject")]
    a = auc(df.loc[df.incorrect == 1, score_col], df.loc[df.incorrect == 0, score_col])
    boot = []
    for idx in rng.integers(0, len(groups), (n_boot, len(groups))):
        boot.append(auc(np.concatenate([groups[i][0] for i in idx]),
                        np.concatenate([groups[i][1] for i in idx])))
    return a, _ci(boot)


def holm(pvals):
    """Holm step-down adjusted p-values. A test without a result counts as p = 1."""
    p = np.where(np.isnan(pvals), 1.0, np.asarray(pvals, float))
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ── Tables ────────────────────────────────────────────────────────────────────
def kimore_subject_table(rec, value_cols):
    """One row per subject x exercise; repeat takes are averaged."""
    keys = ["subject", "exercise"]
    t = rec.groupby(keys, as_index=False).agg(
        {**{c: "mean" for c in value_cols}, "group": "first", "patient": "first",
         "exercise_name": "first", "TS": "first", "PO": "first", "CF": "first"})
    return t


def all_exercise_composite(tab, cols):
    """Per subject, the mean of within-exercise z-scores, so that a subject with a
    missing exercise isn't shifted by how that exercise scores on average."""
    z = tab[["subject", "group"]].copy()
    for c in cols:
        g = tab.groupby("exercise")[c]
        z[c] = (tab[c] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    return z.groupby("subject", as_index=False).agg({**{c: "mean" for c in cols},
                                                     "group": "first"})


# ── Analyses ──────────────────────────────────────────────────────────────────
def _row(role, tid, dataset, test, measure, expect, n, est, ci, p):
    return {"role": role, "id": tid, "dataset": dataset, "test": test, "measure": measure,
            "expected": expect, "n": n, "estimate": est, "ci_low": ci[0], "ci_high": ci[1],
            "p": p}


def analyse_kimore(tab, col="score", n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []

    def rho(role, tid, name, d, y, expect):
        d = d[[col, y]].dropna()
        est, ci, p = spearman_test(d[col], d[y], n_boot, rng)
        rows.append(_row(role, tid, "KIMORE", name, "Spearman rho", expect, str(len(d)),
                         est, ci, p))

    def sep(role, tid, name, d, pos, neg, expect):
        d = d.dropna(subset=[col])
        a, b = d[d.group.isin(pos)][col], d[d.group.isin(neg)][col]
        est, ci, p = auc_test(a, b, n_boot, rng)
        rows.append(_row(role, tid, "KIMORE", name, "AUC", expect, f"{len(a)} vs {len(b)}",
                         est, ci, p))

    key = tab[tab.exercise == KIMORE_KEY_EXERCISE]
    rho("primary", "K1", "Es1 LiftingArms: score vs TS, all subjects", key, "TS", "< 0")
    sep("primary", "K2", "Es1 LiftingArms: stroke vs healthy", key, ("Stroke",),
        GROUPS_HEALTHY, "> 0.5")

    pat = key[key.group.isin(GROUPS_PATIENT)]
    rho("secondary", "", "Es1: score vs TS, patients only", pat, "TS", "< 0")
    rho("secondary", "", "Es1: score vs TS, stroke only", pat[pat.group == "Stroke"], "TS", "< 0")
    rho("secondary", "", "Es1: score vs PO, all subjects", key, "PO", "< 0")
    rho("secondary", "", "Es1: score vs CF, all subjects", key, "CF", "< 0")
    sep("secondary", "", "Es1: stroke vs NotExpert healthy", key, ("Stroke",),
        ("NotExpert",), "> 0.5")
    sep("secondary", "", "Es1: all patients vs healthy", key, GROUPS_PATIENT,
        GROUPS_HEALTHY, "> 0.5")
    for ex, d in tab[tab.exercise != KIMORE_KEY_EXERCISE].groupby("exercise"):
        name = f"Es{ex} {d.exercise_name.iloc[0]}"
        rho("secondary", "", f"{name}: score vs TS, all subjects", d, "TS", "unclear")
        sep("secondary", "", f"{name}: stroke vs healthy", d, ("Stroke",), GROUPS_HEALTHY,
            "unclear")
    comp = all_exercise_composite(tab, [col, "TS"])
    rho("secondary", "", "All exercises combined: score vs TS", comp, "TS", "unclear")
    sep("secondary", "", "All exercises combined: stroke vs healthy", comp, ("Stroke",),
        GROUPS_HEALTHY, "unclear")
    return rows


def kimore_movement_check(tab):
    """Does the matching class probability rise when the exercise asks for that movement?"""
    rows = []
    for ex, col in ((3, "p_TrunkRotation"), (2, "p_TrunkLean")):
        w = tab.pivot(index="subject", columns="exercise", values=col)
        if ex not in w or KIMORE_KEY_EXERCISE not in w:
            continue
        w = w[[ex, KIMORE_KEY_EXERCISE]].dropna()
        d = w[ex] - w[KIMORE_KEY_EXERCISE]
        p = (float(stats.wilcoxon(d).pvalue) if len(d) >= 6 and (d != 0).any() else np.nan)
        rows.append({"check": f"{col} in Es{ex} vs Es1", "n": len(d),
                     "mean_matching": w[ex].mean(), "mean_Es1": w[KIMORE_KEY_EXERCISE].mean(),
                     "share_of_people_higher": float((d > 0).mean()) if len(d) else np.nan,
                     "p_wilcoxon": p})
    return rows


def analyse_irds(rec, col="score", n_boot=2000, n_perm=5000, seed=0):
    rng = np.random.default_rng(seed)
    pat = rec[rec.group == "patient"]
    rows = []

    def strat(role, tid, name, d):
        est, ci, p, n, k = stratified_auc_test(d, col, n_boot, n_perm, rng)
        rows.append(_row(role, tid, "IRDS", name, "AUC (within patient + gesture)", "> 0.5",
                         f"{n} reps, {k} patients", est, ci, p))

    def plain(name, d):
        if d["incorrect"].nunique() < 2:
            return
        est, ci = cluster_auc_ci(d, col, n_boot, rng)
        rows.append(_row("secondary", "", "IRDS", name, "AUC", "> 0.5",
                         f"{int(d.incorrect.sum())} vs {int((1 - d.incorrect).sum())} reps",
                         est, ci, np.nan))

    strat("primary", "I1", "Patients: incorrect vs correct, same patient and gesture", pat)
    strat("secondary", "", "Same, only repetitions of 64+ frames (no padding)",
          pat[~pat["padded"].astype(bool)])
    plain("Patients: incorrect vs correct, all repetitions pooled", pat)
    for g, d in pat.groupby("gesture_name", sort=True):
        plain(f"Patients, {g}: incorrect vs correct", d)
    subj = rec.groupby("subject", as_index=False).agg({col: "mean", "group": "first"})
    a, b = subj[subj.group == "patient"][col], subj[subj.group == "healthy"][col]
    est, ci, p = auc_test(a, b, n_boot, rng)
    rows.append(_row("secondary", "", "IRDS", "Patients vs healthy, mean score per person",
                     "AUC", "> 0.5", f"{len(a)} vs {len(b)}", est, ci, p))
    return rows
