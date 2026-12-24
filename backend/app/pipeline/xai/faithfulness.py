"""Offline global perturbation checks. No refitting and no causal interpretation."""

import numpy as np
from scipy.stats import spearmanr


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
    k = min(k, len(left))
    a, b = [np.array([table[c] for c in left]) for table in (left, right)]
    rho = float(spearmanr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None

    def leading(table):
        return set(sorted(table, key=lambda c: (-table[c], c))[:k])

    return {"spearman": rho, "overlap": len(leading(left) & leading(right)) / k, "k": k}


def perturb(model, x, y, importance, classification, *, repeats=5, seed=814):
    """Jointly shuffle equally sized sets. Pair permutations across all arms."""
    if (
        not x.index.equals(y.index)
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
    actual = y.to_numpy()

    def predict(frame):
        if classification:
            probs = np.asarray(model.predict_proba(frame))
            chosen = np.asarray(model.classes_)[probs.argmax(axis=1)]
            return probs, float((chosen != actual).mean())
        pred = np.asarray(model.predict(frame)).reshape(-1)
        return pred, float(np.mean(np.abs(actual - pred)))

    base, loss = predict(x)
    arms = {key: [] for key in ("top", "bottom", "random")}
    for _ in range(repeats):
        order = rng.permutation(len(x))
        sets = {
            "top": columns[:k],
            "bottom": columns[-k:],
            "random": rng.choice(columns, k, replace=False).tolist(),
        }
        for key, names in sets.items():
            changed = x.copy()
            for c in names:
                changed[c] = x[c].to_numpy()[order]
            values, error = predict(changed)
            delta = np.abs(values - base)
            shift = delta.sum(axis=1).mean() / 2 if classification else delta.mean()
            arms[key].append(
                {"columns": names, "shift": float(shift), "loss_change": error - loss}
            )
    return {
        "rows": len(x),
        "seed": seed,
        "loss": loss,
        "trials": arms,
        "mean_shift": {
            key: float(np.mean([v["shift"] for v in trials]))
            for key, trials in arms.items()
        },
    }
