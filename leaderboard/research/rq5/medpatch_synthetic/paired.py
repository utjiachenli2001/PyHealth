"""Aggregate a paired test cohort in memory. Nothing is written to disk.

Each seed maps to four aligned vectors: patient group, binary label,
MedPatch probability, logistic baseline probability. Patient group keys
must be stable across seeds. Input rows are paired *before* calling this API.
"""
import json
from pathlib import Path

import numpy as np


def read_plan():
    # Flow-style JSON is a YAML subset and needs no extra parser.
    return json.loads(Path(__file__).with_name("medpatch-mortality.yaml").read_text())


def _rank_table(labels, predictions, patient):
    """Pre-sort once. Equal scores must enter the precision curve together."""
    order = np.argsort(-predictions)
    y = labels[order]
    p = patient[order]
    cut = np.r_[0, np.flatnonzero(np.diff(predictions[order])) + 1]

    def score(counts):
        weights = counts[p]
        pos = np.add.reduceat(weights * y, cut)
        neg = np.add.reduceat(weights * (1 - y), cut)
        n1, n0 = pos.sum(), neg.sum()
        if not n1 or not n0:
            return None
        # A tie contributes half a positive-vs-negative win.
        roc = pos @ (n0 - np.cumsum(neg) + 0.5*neg) / (n0*n1)
        precision = np.cumsum(pos) / np.maximum(1, np.cumsum(pos + neg))
        return np.array([roc, pos @ precision / n1])

    return score


def resample(by_seed, draws=1000, rng_seed=0):
    """Bootstrap patients jointly across models and seeds with fixed checkpoints."""
    plan = read_plan()
    seeds = plan["controls"]["seeds"]
    if set(by_seed) != set(seeds):
        raise ValueError("Paired predictions required for every configured seed")
    groups = np.unique(np.concatenate([by_seed[s][0] for s in seeds]))
    scorers = []
    for s in seeds:
        ids, y, port, baseline = map(np.asarray, by_seed[s])
        if not (ids.ndim == 1 and ids.shape == y.shape == port.shape == baseline.shape):
            raise ValueError("Expected aligned 1D prediction vectors")
        if set(y.tolist()) != {0, 1}:
            raise ValueError("A complete seed needs both binary outcomes")
        for prob in (port, baseline):
            prob = prob.astype(float)
            if not np.all((prob >= 0) & (prob <= 1)):
                raise ValueError("Invalid probability")
            scorers.append(_rank_table(y.astype(int), prob, np.searchsorted(groups, ids)))

    def aggregate(counts):
        values = [fn(counts) for fn in scorers]
        if any(x is None for x in values):
            return None
        return np.asarray(values).reshape(len(seeds), 2, 2).mean(axis=0)

    n = len(groups)
    full = aggregate(np.ones(n, dtype=int))
    rng = np.random.default_rng(rng_seed)
    samples = []
    for _ in range(draws):
        sample = aggregate(np.bincount(rng.integers(n, size=n), minlength=n))
        if sample is not None:
            samples.append(sample)
    if not samples:
        raise ValueError("No joint draw contains both classes for all seeds")
    return full, np.asarray(samples)


def compare(by_seed, draws=1000, rng_seed=0):
    """Prepare aggregate intervals for an authorized comparison."""
    plan = read_plan()
    full, boot = resample(by_seed, draws, rng_seed)

    def interval(value, distribution):
        return {"estimate": float(value),
                "ci95": np.quantile(distribution, [0.025, 0.975]).tolist()}

    out = {"valid_draws": len(boot), "skipped": draws - len(boot),
           "bootstrap_seed": rng_seed, "metrics": {}}
    targets = {m["name"]: m["reported_value"] for m in plan["paper"]["metrics"]}
    for i, name in enumerate(("roc_auc", "pr_auc")):
        a, b = full[:, i]
        reference = targets[name]
        out["metrics"][name] = {
            "reported": reference,
            "port": interval(a, boot[:, 0, i]),
            "baseline": interval(b, boot[:, 1, i]),
            "port_minus_baseline": interval(a-b, boot[:, 0, i] - boot[:, 1, i]),
            "port_minus_paper": (interval(a-reference, boot[:, 0, i]-reference)
                                 if name == "roc_auc" else None),
        }
    return out
