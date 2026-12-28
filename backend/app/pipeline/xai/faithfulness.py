"""Offline global perturbation checks. No refitting and no causal interpretation."""

import numpy as np
import pandas as pd

from .stability import compare_ranks


def ranking(outputs):
    """Equal weight per raw model output, deterministic tie breaking."""
    keys = list(outputs[0].importance)
    if any(set(o.importance) != set(keys) for o in outputs):
        raise ValueError("Inconsistent feature groups")
    means = np.mean([[o.importance[c] for c in keys] for o in outputs], axis=0)
    return dict(
        sorted(
            zip(keys, map(float, means), strict=True),
            key=lambda item: (-item[1], item[0]),
        )
    )


def agreement(left, right, k=5):
    if not left or set(left) != set(right):
        raise ValueError("Rankings must contain the same features")
    if k < 1:
        raise ValueError("Choose a positive ranking cutoff")
    k = min(k, len(left) - 1)
    a, b = [np.array([table[c] for c in left]) for table in (left, right)]
    if not np.isfinite([a, b]).all() or (a < 0).any() or (b < 0).any():
        raise ValueError("Expected finite, nonnegative importance")
    # Use a symmetric denominator. Shared zeroes cannot inflate agreement.
    for scores in (a, b):
        scores[scores <= 1e-12 * scores.max()] = 0
        scores[np.isclose(scores, scores.max(), atol=0, rtol=1e-12)] = scores.max()
    k = min(k, max(int(np.count_nonzero(a)), int(np.count_nonzero(b))))
    if not k or not np.ptp(a) or not np.ptp(b):
        return {"spearman": None, "overlap": None, "k": k}
    rho, overlap, _ = compare_ranks(a, b[None, :], k, positive_only=True)
    return {"spearman": round(float(rho[0]), 15), "overlap": float(overlap[0]), "k": k}


def perturb(
    model, x, y, importance, classification, *, repeats=5, seed=814, blocks=None
):
    """Jointly shuffle equally sized sets. Pair permutations across all arms."""
    if (
        not x.index.equals(y.index)
        or not x.index.is_unique
        or not x.columns.is_unique
        or y.isna().any()
        or not np.isfinite(list(importance.values())).all()
        or len(x) < 2
        or repeats < 1
        or set(x) != set(importance)
    ):
        raise ValueError("Invalid perturbation sample or feature alignment")
    rng = np.random.default_rng(seed)
    columns = sorted(importance, key=lambda c: (-importance[c], c))
    k = min(3, len(columns) // 2)
    if k < 1:
        raise ValueError("At least two features required")
    actual = y.to_numpy() if classification else y.to_numpy(dtype=float)
    groups = None
    if blocks is not None:
        if (
            not isinstance(blocks, pd.Series)
            or not x.index.equals(blocks.index)
            or blocks.isna().any()
        ):
            raise ValueError("Supply one aligned, nonmissing block per row")
        groups = list(
            blocks.groupby(blocks, observed=True, sort=False).indices.values()
        )
        if any(len(g) < 2 for g in groups):
            raise ValueError("Each permutation block needs at least two rows")

    def predict(frame):
        if classification:
            probs = np.asarray(model.predict_proba(frame), dtype=float)
            if (
                probs.shape != (len(frame), len(model.classes_))
                or not np.isfinite(probs).all()
                or (probs < 0).any()
                or (probs > 1).any()
                or not np.allclose(probs.sum(axis=1), 1, rtol=1e-5, atol=1e-6)
            ):
                raise ValueError("Invalid probabilities for sensitivity comparison")
            chosen = np.asarray(model.predict(frame)).reshape(-1)
            if (
                chosen.shape != actual.shape
                or not np.isin(chosen, model.classes_).all()
            ):
                raise ValueError("Invalid predicted classes")
            return probs, float((chosen != actual).mean())
        pred = np.asarray(model.predict(frame), dtype=float).reshape(-1)
        if pred.shape != actual.shape or not np.isfinite(pred).all():
            raise ValueError("Invalid regression predictions")
        return pred, float(np.mean(np.abs(actual - pred)))

    base, loss = predict(x)
    arms = {key: [] for key in ("top", "bottom", "random")}
    for _ in range(repeats):
        if groups is None:
            order = rng.permutation(len(x))
        else:
            order = np.arange(len(x))
            for group in groups:
                order[group] = rng.permutation(group)
        sets = {
            "top": columns[:k],
            "bottom": columns[-k:],
            "random": rng.choice(columns, k, replace=False).tolist(),
        }
        for key, names in sets.items():
            changed = x.copy()
            for c in names:
                changed[c] = x[c].array.take(order)
            values, error = predict(changed)
            delta = np.abs(values - base)
            shift = delta.sum(axis=1).mean() / 2 if classification else delta.mean()
            arms[key].append(
                {"columns": names, "shift": float(shift), "loss_change": error - loss}
            )
    return {
        "rows": len(x),
        "permutation": "within_blocks" if groups is not None else "unrestricted",
        "block_count": len(groups) if groups is not None else 0,
        "seed": seed,
        "loss": loss,
        "trials": arms,
        "mean_shift": {
            key: float(np.mean([v["shift"] for v in trials]))
            for key, trials in arms.items()
        },
    }
