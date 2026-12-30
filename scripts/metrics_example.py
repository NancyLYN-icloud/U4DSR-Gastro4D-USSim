"""Worked examples of the manuscript's surface and displacement metrics.

This standalone illustration was written from the supplementary equations.
It uses invented 3D coordinates in millimetres and is independent of the
original experiments. It neither loads study data nor reproduces study results.
Run from the repository root with Python 3.10+ using python3 scripts/metrics_example.py.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import dist, fsum, isclose, isfinite
from statistics import fmean, pstdev
from typing import NamedTuple

Point = tuple[float, float, float]
Surface = Sequence[Point]


class SurfaceMetrics(NamedTuple):
    cd_mm2: float
    hd95_mm: float
    assd_mm: float


class Registration(NamedTuple):
    """One reference-phase triangle and barycentric weights per material point."""

    triangle: tuple[int, int, int]
    weights: tuple[float, float, float]


def _check_points(points: Surface) -> None:
    if not points or any(len(p) != 3 or not all(map(isfinite, p)) for p in points):
        raise ValueError("Supply a nonempty set of finite 3D points.")


def _p95(values: list[float]) -> float:
    """Linearly interpolate at zero-based rank 0.95 * (n - 1)."""
    ordered = sorted(values)
    i, remainder = divmod(95 * (len(values) - 1), 100)
    if not remainder:
        return ordered[i]
    return ordered[i] + (ordered[i + 1] - ordered[i]) * remainder / 100


def surface_metrics(a: Surface, b: Surface) -> SurfaceMetrics:
    """Compare small, already sampled surfaces by exhaustive nearest neighbours."""
    _check_points(a)
    _check_points(b)
    ab = [min(dist(p, q) for q in b) for p in a]
    ba = [min(dist(q, p) for p in a) for q in b]
    return SurfaceMetrics(
        fmean(d * d for d in ab) + fmean(d * d for d in ba),
        max(_p95(ab), _p95(ba)),
        (fmean(ab) + fmean(ba)) / 2,
    )


def temporal_jitter(surfaces: Sequence[Surface]) -> float:
    """Population SD (mm) of consecutive ASSDs, excluding the closing step."""
    if len(surfaces) < 2:
        raise ValueError("TJ requires at least two phases.")
    return pstdev(surface_metrics(a, b).assd_mm for a, b in zip(surfaces, surfaces[1:]))


def displacement_epe(
    vertices: Sequence[Surface],
    reference: Sequence[Surface],
    registrations: Sequence[Registration],
) -> float:
    """Mean displacement error (mm) over material points and nonzero phases.

    Both sequences are phase-major. Each predicted mesh has the same indexed
    vertices. reference[j][q] is the known position of point q at phase j.
    Supply a registration for each point at phase zero. Its face and weights
    remain fixed even when another face subsequently becomes closer.
    """
    if len(vertices) < 2 or len(vertices) != len(reference) or not registrations:
        raise ValueError("Supply matching sequences of at least two phases and a point map.")
    n = len(vertices[0])
    for mesh, points in zip(vertices, reference):
        _check_points(mesh)
        _check_points(points)
        if len(mesh) != n or len(points) != len(registrations):
            raise ValueError("Vertex and material point counts must be constant.")

    errors = []
    for q, (triangle, weights) in enumerate(registrations):
        if (len(triangle) != 3 or len(set(triangle)) != 3
                or any(type(i) is not int or not 0 <= i < n for i in triangle)):
            raise ValueError("Each triangle needs three distinct, valid vertex indices.")
        if (len(weights) != 3 or any(not 0 <= w <= 1 for w in weights)
                or not isclose(fsum(weights), 1.0, rel_tol=1e-12)):
            raise ValueError("Three nonnegative barycentric weights must sum to one.")

        # Fixed weights let us interpolate vertex displacements directly.
        for j in range(1, len(vertices)):
            predicted = tuple(
                fsum(w * (vertices[j][v][k] - vertices[0][v][k])
                     for v, w in zip(triangle, weights))
                for k in range(3)
            )
            actual = tuple(reference[j][q][k] - reference[0][q][k] for k in range(3))
            errors.append(dist(predicted, actual))
    return fmean(errors)


def main() -> None:
    print("Hand-made triangle example only. No experimental data.")
    triangle = [(0, 0, 0), (4, 0, 0), (0, 4, 0)]
    heights = [0, 1, 3]
    moving = [[(x, y, z + h) for x, y, z in triangle] for h in heights]
    reference = [[(1, 1, h)] for h in heights]
    mapping = [Registration((0, 1, 2), (0.5, 0.25, 0.25))]
    print("First and last moving surfaces", surface_metrics(moving[0], moving[-1]))
    for name, sequence in [("Static", [triangle] * 3), ("Moving", moving)]:
        tj = temporal_jitter(sequence)
        epe = displacement_epe(sequence, reference, mapping)
        print(f"{name:6}  TJ = {tj:g} mm  EPE = {epe:g} mm")


if __name__ == "__main__":
    main()
