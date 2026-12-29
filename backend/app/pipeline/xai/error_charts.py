"""Aggregate full-test diagnostics. No raw rows, inferred costs or fitted curves."""

from html import escape

import numpy as np

from .contracts import ErrorBin, ErrorChart


def collect(result, actual, prediction, probabilities):
    truth, pred = np.asarray(actual).reshape(-1), np.asarray(prediction).reshape(-1)
    n = result.split.test_rows
    if len(truth) != n or len(pred) != n:
        raise ValueError("Test size mismatch")
    labels = result.class_labels
    if labels:
        if len(labels) > 12:
            raise ValueError("Large class matrix")
        idx = {v: i for i, v in enumerate(labels)}
        matrix = np.zeros((len(idx), len(idx)), dtype=int)
        np.add.at(matrix, ([idx[v] for v in truth], [idx[v] for v in pred]), 1)
        # Reliability of the predicted class, including models with a custom decision rule.
        prob = np.asarray(probabilities, dtype=float)
        if (
            prob.shape != (n, len(idx))
            or not np.isfinite(prob).all()
            or np.any((prob < 0) | (prob > 1))
            or not np.allclose(prob.sum(axis=1), 1, atol=1e-6)
        ):
            raise ValueError("Invalid probabilities")
        x = prob[np.arange(n), [idx[v] for v in pred]]
        y = (truth == pred).astype(float)
        bins = np.searchsorted(np.arange(1, 10) / 10, x, side="right")
        groups = [np.flatnonzero(bins == i) for i in range(10)]
    else:
        matrix = np.empty((0, 0))
        x, y = pred.astype(float), truth.astype(float)
        # Keep equal predictions together. Fold the tail into a group with >= 10 cases.
        if n < 10:
            raise ValueError("Too few rows for grouped regression")
        cuts = np.unique(
            np.quantile(x, np.arange(1, min(10, n // 10)) / min(10, n // 10))
        )
        ids = np.searchsorted(cuts, x)
        groups = []
        start = 0
        for i in range(len(cuts) + 1):
            group = np.flatnonzero((ids >= start) & (ids <= i))
            if len(group) >= 10 and (np.sum(ids > i) >= 10 or i == len(cuts)):
                groups.append(group)
                start = i + 1
    records = [
        ErrorBin(n=len(g), estimate=float(x[g].mean()), observed=float(y[g].mean()))
        for g in groups
        if len(g)
    ]
    return ErrorChart(matrix=matrix.tolist(), bins=records)


def describe(chart, r):
    if chart.matrix:
        yield "Actual classes down the rows, predicted classes across. Diagonal counts are correct. Check small classes separately."
        yield "Columns in order — " + ", ".join(map(str, r.class_labels))
        for label, counts in zip(r.class_labels, chart.matrix, strict=True):
            yield f"Actual {label} — " + " | ".join(map(str, counts))
        yield "Calibration groups use the probability assigned to the predicted class in ten equal-width bands. Only occupied bands appear. Small groups can be misleading."
    else:
        yield "Test cases grouped by predicted value. Positive gaps indicate underprediction on average. Opposite errors can cancel within a group."
    for b in chart.bins:
        if chart.matrix:
            yield f"{b.n} cases · mean probability {b.estimate:.1%} · correct {b.observed:.1%}"
        else:
            yield f"{b.n} cases · mean prediction {b.estimate:.5g} · actual mean {b.observed:.5g} · gap {b.observed - b.estimate:+.5g}"


def matrix_table(chart, r):
    labels = [escape(str(v)) for v in r.class_labels]
    headings = "".join(f'<th scope="col">{name}</th>' for name in labels)
    rows = []
    for name, counts in zip(labels, chart.matrix, strict=True):
        total = sum(counts)
        cells = "".join(
            f'<td style="background:rgba(0,104,128,{0.32 * n / max(1, total):.3f})">{n}</td>'
            for n in counts
        )
        rows.append(f'<tr><th scope="row">{name}</th>{cells}</tr>')
    return (
        '<div style="overflow:auto"><table><caption>Test confusion matrix. Darker cells mean a larger share of that actual class.</caption>'
        f"<thead><tr><th>Actual / predicted</th>{headings}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def plot(chart):
    marks = []
    if chart.matrix:
        low, high = 0, 1
    else:
        values = [v for b in chart.bins for v in (b.estimate, b.observed)]
        low, high = min(values), max(values)
    if low == high or not np.isfinite(high - low):
        return "<p>No usable variation for plotting. Read the group values above.</p>"
    for i, b in enumerate(chart.bins, 1):
        x = 60 + (b.estimate - low) / (high - low) * 310
        y = 340 - (b.observed - low) / (high - low) * 310
        marks.append(
            f'<circle cx="{x}" cy="{y}" r="5" fill="#00677c"/><text x="{x + 7}" y="{y}">{i}</text>'
        )
    xaxis, yaxis = (
        ("Mean probability", "Fraction correct")
        if chart.matrix
        else ("Mean prediction", "Mean actual")
    )
    return (
        '<figure><svg role="img" aria-label="Group comparison with equality line" viewBox="0 0 440 400" style="display:block;width:100%;max-width:460px">'
        '<path d="M60 30V340H370 M60 340L370 30" stroke="#566777" fill="none"/>'
        f'<text transform="translate(17,250) rotate(-90)">{yaxis}</text><text x="145" y="386">{xaxis}</text>'
        f'<text x="40" y="363">{low:.4g}</text><text x="330" y="363">{high:.4g}</text>'
        f"{''.join(marks)}</svg><figcaption>Both axes run from {low:.4g} to {high:.4g}. Numbers follow the group list. Above the line means the observed value was higher. Each dot is a group, regardless of size.</figcaption></figure>"
    )
