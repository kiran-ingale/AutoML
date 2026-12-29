"""Compare stated class confidence with actual success on the same eligible rows."""

import numpy as np

from .contracts import BandCheck
from .fairness import eligible_groups, group_name


def calculate(a, test, y, pred, prob, labels, timer):
    opts = a.options
    if not opts.protected:
        a.limitations.append("Group calibration requires explicitly approved columns.")
        return
    if not labels or pred is None or prob is None:
        a.limitations.append(
            "Group calibration requires reproduced classification probabilities."
        )
        return
    index = {v: i for i, v in enumerate(labels)}
    values = np.asarray(prob, dtype=float)
    if (
        values.shape != (len(test), len(labels))
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
        or not np.allclose(values.sum(axis=1), 1, atol=1e-6)
    ):
        a.limitations.append(
            "Group calibration unavailable for invalid probability rows."
        )
        return
    confidence = values[np.arange(len(test)), [index[v] for v in pred]]
    bands = np.searchsorted([0.2, 0.4, 0.6, 0.8], confidence, side="right")
    correct = pred == np.asarray(y)
    result = []
    skipped = 0

    def note(kind, detail, n, **extra):
        a.limitations.append("Calibration review. " + detail)

    for spec in [
        (name,) for name in dict.fromkeys(opts.protected)
    ] + opts.intersections:
        timer.check()
        selected = eligible_groups(note, test, spec, True)
        if selected is None:
            continue
        keep, groups = selected
        codes = bands[keep]

        score = confidence[keep]
        hits = correct[keep]

        def aggregate(pos, codes=codes, score=score, hits=hits):
            return (
                np.bincount(codes[pos], minlength=5),
                np.bincount(codes[pos], weights=score[pos], minlength=5),
                np.bincount(codes[pos], weights=hits[pos], minlength=5),
            )

        totals, sums, wins = aggregate(slice(None))
        for group, ix in groups.items():
            counts, amount, won = aggregate(ix)
            for i, n in enumerate(counts):
                if not n:
                    continue
                other = totals[i] - n
                if min(n, other) < opts.minimum_group or len(result) >= 100:
                    skipped += 1
                    continue
                result.append(
                    BandCheck(
                        group=group_name(spec, group),
                        band=i,
                        n=int(n),
                        other=int(other),
                        correct=int(won[i]),
                        other_correct=int(wins[i] - won[i]),
                        confidence=float(np.clip(amount[i] / n, 0, 1)),
                        other_confidence=float(
                            np.clip((sums[i] - amount[i]) / other, 0, 1)
                        ),
                    )
                )
    if skipped:
        a.limitations.append(
            f"Group calibration omitted {skipped} comparisons due to minimum support or the 100-comparison limit."
        )
    a.calibration = result


def explain(a):
    if not a.calibration:
        yield "No supported comparison. Check group permissions, classification probabilities and group sizes."
        return
    yield "Within each probability band, compare the model's average probability for its predicted label with how often it was correct. A positive gap means overconfidence. A negative gap means underconfidence."
    yield "Other rows exclude missing group labels and use the same band. These checks overlap. Different case mixes can affect the gaps. They cannot establish bias or fairness."
    for b in a.calibration:
        gap = b.confidence - b.correct / b.n
        other = b.other_confidence - b.other_correct / b.other
        end = "through" if b.band == 4 else "to below"
        yield f"{b.group}, {20 * b.band}% {end} {20 * (b.band + 1)}% probability. Mean {b.confidence:.1%}, correct {b.correct} of {b.n} ({b.correct / b.n:.1%}). Gap {100 * gap:+.2f} percentage points. Other eligible rows {b.other_correct} of {b.other} correct, mean {b.other_confidence:.1%}, gap {100 * other:+.2f} points."
