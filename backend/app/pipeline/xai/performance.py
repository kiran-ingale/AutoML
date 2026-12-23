"""Estimates for numerical arrays, and cooperative elapsed time limits."""

from contextlib import contextmanager
from time import perf_counter

from .capabilities import Unsupported


class AnalysisTimeout(Exception):
    pass


class Timer:
    def __init__(self, evidence, seconds):
        self.start = perf_counter()
        self.evidence = evidence
        self.limit = seconds

    def check(self):
        if self.limit is not None and perf_counter() - self.start >= self.limit:
            raise AnalysisTimeout(
                "Analysis time budget reached. Allow more time or request fewer rows."
            )

    @contextmanager
    def stage(self, name):
        self.check()
        start = perf_counter()
        try:
            yield
        finally:
            self.evidence.seconds[name] = perf_counter() - start


def batch_plan(opts, n, width, outputs, groups):
    # Retained grouped contributions, plus two float64 batch buffers and raw scores.
    retained = 8 * n * groups * outputs
    per_row = 8 * (2 * (width + 1) + 1) * outputs
    rows = min(n, opts.batch_size)
    if opts.max_array_bytes is not None:
        rows = min(rows, (opts.max_array_bytes - retained) // per_row)
    if rows < 1:
        raise ValueError(
            "Array budget cannot fit the grouped values and one batch. Reduce sample or increase max_array_bytes."
        )
    return rows, retained + rows * per_row


def sample_limit(opts, width, labels, population):
    if width < 1:
        raise Unsupported("A sample requires at least one feature.")
    if not opts.adaptive_sample or opts.sampling == "full":
        return opts.sample
    outputs = max(1, len(labels or []))
    limit = opts.max_contribution_values // ((width + 1) * outputs)
    if opts.max_array_bytes is not None:
        limit = min(
            limit,
            (opts.max_array_bytes // (8 * outputs) - 2 * (width + 1) - 1) // width,
        )
    if limit >= min(opts.sample, population):
        return opts.sample
    if limit < (len(labels) if labels and opts.sampling == "auto" else 1):
        raise Unsupported(
            "Budget too small for representative sampling. Increase the array or contribution limit."
        )
    return limit
