"""Standalone reference for the manuscript's timing and reliability equations.

This newly written example uses hand-made numbers. It is independent of the
original experimental pipeline and does not reproduce any study results.
Run with Python 3.10+ from the repository root: python3 scripts/phase_example.py
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from math import ceil, isfinite
from statistics import NormalDist, fmean, mean, median
from typing import NamedTuple


class Frame(NamedTuple):
    interval: int
    monitor: int
    linear: float
    warped: float


class Prediction(NamedTuple):
    period: float
    peaks: tuple[float, ...]
    target: float
    interval_count: int
    frames: tuple[Frame, ...]


def _time(value: float) -> Fraction:
    # Decimal timestamps avoid an extra near-zero interval at e.g. 0.3 / 0.1.
    if not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError("Times must be finite numbers.")
    return Fraction(str(value))


def _elapsed(timestamps: Sequence[float]) -> list[Fraction]:
    times = [_time(t) for t in timestamps]
    if len(times) < 2 or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Provide at least two strictly increasing sweep times.")
    return [t - times[0] for t in times]


def _wrap(value: float) -> float:
    phase = value % 1.0
    return 0.0 if phase == 1.0 else phase  # Tiny negative inputs may round up.


def predict(
    cycles: Sequence[tuple[float, float, float]], timestamps: Sequence[float]
) -> Prediction:
    """Transfer ordered (start, peak, end) events to a sweep on its own clock.

    The sweep starts at phase zero. Internal boundaries belong to the interval
    on their right. The last frame ends the final interval and wraps to zero.
    At exact half-integer monitor indices this example uses ties-to-even.
    """
    if not cycles:
        raise ValueError("Phase is undefined without a complete monitor cycle.")
    durations, peaks = [], []
    previous_end = None
    for cycle in cycles:
        start, peak, end = map(_time, cycle)
        if not start < peak < end or (previous_end is not None and start < previous_end):
            raise ValueError("Use ordered, non-overlapping cycles with start < peak < end.")
        previous_end = end
        durations.append(end - start)
        fraction = (peak - start) / (end - start)
        peaks.append(min(Fraction(4, 5), max(Fraction(1, 5), fraction)))

    period, target = mean(durations), median(peaks)
    elapsed = _elapsed(timestamps)
    count = ceil(elapsed[-1] / period)
    frames = []
    for t in elapsed:
        k = min(t // period, count - 1)
        m = round(Fraction(k * (len(peaks) - 1), max(count - 1, 1)))
        start = k * period
        end = min((k + 1) * period, elapsed[-1])
        u, p = (t - start) / (end - start), peaks[m]
        if u <= p:
            w = target * u / p
        else:
            w = target + (1 - target) * (u - p) / (1 - p)
        frames.append(Frame(k, m, _wrap(float(u)), _wrap(float(w))))
    return Prediction(float(period), tuple(map(float, peaks)), float(target), count, tuple(frames))


def circular_error(prediction: float, reference: float) -> float:
    """Shortest distance on the unit circle, in cycles."""
    if not (isfinite(prediction) and isfinite(reference)):
        raise ValueError("Phases must be finite.")
    difference = abs(_wrap(prediction) - _wrap(reference))
    return min(difference, 1 - difference)


def timing_scores(
    timestamps: Sequence[float],
    linear: Sequence[float | None],
    warped: Sequence[float | None],
    reference: Sequence[float | None],
) -> tuple[float, float] | None:
    """Return paired (linear, warped) scores before reference shifting.

    Split elapsed time first, assigning boundary frames to the later third.
    Use None to exclude a frame from both methods. An empty third makes
    the paired result undefined, even if the other two contain many frames.
    """
    elapsed = _elapsed(timestamps)
    groups = [[], [], []]
    for t, a, b, truth in zip(elapsed, linear, warped, reference, strict=True):
        if a is None or b is None or truth is None:
            continue
        third = min(2, (3 * t) // elapsed[-1])
        groups[third].append((circular_error(a, truth), circular_error(b, truth)))
    if not all(groups):
        return None

    def score(column: int) -> float:
        return fmean(fmean(pair[column] for pair in group) for group in groups)

    return score(0), score(1)


def reliability(
    contour: float | None, image: float | None, pose: float | None,
    *, has_contour: bool, valid_pose: bool,
) -> float | None:
    """Return None for excluded frames. Missing scores differ from failed geometry."""
    if not has_contour or not valid_pose:
        return None
    total = weight = 0.0
    for value, factor in ((contour, 0.50), (image, 0.25), (pose, 0.25)):
        if value is None:
            continue
        if not 0 <= value <= 1:
            raise ValueError("Use quality scores in [0, 1] or None for missing scores.")
        total += factor * value
        weight += factor
    return min(1.0, max(0.2, total / weight)) if weight else None


def expected_loss(phase: float, sigma: float, loss: Callable[[float], float]) -> float:
    """Average a frame loss at seven wrapped midpoint quantiles, in cycles.

    Supply a positive scale externally. The example does not estimate sigma.
    """
    if not isfinite(phase) or not isfinite(sigma) or sigma <= 0:
        raise ValueError("Use a finite phase and a finite positive scale.")
    normal = NormalDist()
    nodes = (normal.inv_cdf((i + 0.5) / 7) for i in range(7))
    return fmean(loss(_wrap(phase + sigma * z)) for z in nodes)


def main() -> None:
    print("Hand-made formula example only. No experimental data or fitted model.")
    times = [15, 16, 18, 20, 22.5, 25, 26.5, 27]
    result = predict([(0, 0.4, 4), (4, 8.5, 10)], times)
    print(f"Mean period: {result.period:g} s | peaks: {result.peaks} | target: {result.target:g}")
    print(" time (s)  interval  monitor   linear   warped")
    for t, row in zip(times, result.frames):
        print(f"{t:9.2f}{row.interval:10d}{row.monitor:9d}{row.linear:9.4f}{row.warped:9.4f}")
    # Only the scoring step sees these hypothetical reference phases.
    truth = [0.96, 0.31, None, 0.07, 0.48, 0.02, 0.52, 0.93]
    scores = timing_scores(times, [f.linear for f in result.frames],
                           [f.warped for f in result.frames], truth)
    linear, warped = scores
    print(f"Equal-third errors (cycles): linear={linear:.6f}, warped={warped:.6f}")
    weight = reliability(0.9, None, 0.6, has_contour=True, valid_pose=True)
    print(f"Reliability with no image score: {weight:.3f}")
    loss = expected_loss(0.02, 0.05, lambda p: circular_error(p, 0.98) ** 2)
    print(f"Seven-node mean of a toy squared circular loss: {loss:.6f}")


if __name__ == "__main__":
    main()
