# From tracked sections to a moving gastric surface

## Timing and observation quality

[Phase example](../scripts/phase_example.py) implements the timing rules in equations (1) and (2) and the supplementary observation model. Each monitoring cycle supplies a duration and a peak fraction clipped to [0.2, 0.8]. The mean duration partitions the sweep. Matching the relative order of cycles transfers the peak fractions without observing contraction peaks during the sweep. The final interval is rescaled even if it is incomplete.

The piecewise linear map fixes both boundaries and maps each source peak to the median peak. Identical peak fractions yield linear assignment. The first frame defines the origin, so a delay between recordings can introduce a phase offset. The example uses ties-to-even for half-integer cycle indices and includes a boundary test.

![Timing template and tracked observations in the acquisition workflow](../assets/figures/paoc_overview.png)

The reliability score combines contour, image and pose quality with weights 0.50, 0.25 and 0.25. Missing components require renormalisation. Empty contours and invalid poses are excluded. For eligible frames the minimum reliability is 0.2. Phase uncertainty is a separate distribution. Seven midpoint quantiles of a wrapped normal approximate an expectation for each frame. The caller supplies the phase scale in cycles.

## Mesh and reference phase

The manuscript predicts the positions of vertices on a fixed set of triangular faces. After moving the selected reference phase to zero,

$$
V(\phi)=V_0+\sum_{r=1}^{R}a_r(\phi)B_r+R_\theta(V_0,\phi).
$$

The coefficient and residual outputs each have their value at zero subtracted. This enforces the reference position. Using raw phase alongside harmonic features allows a mismatch at the cycle boundary, which is penalised during fitting. The [mesh example](../scripts/mesh_example.py) evaluates this construction and its penalties on synthetic geometry with supplied modes.

A tracked outline constrains where a surface intersects a plane. Its points do not by themselves identify a material trajectory. In simulation a separate reference registration fixes one triangle and a set of barycentric weights per material point for the entire cycle. See the [metrics example](../scripts/metrics_example.py).

## Which implementation am I running?

| Feature | Manuscript specification | Earlier package and synthetic demo |
| --- | --- | --- |
| Timing | Predict sweep intervals from the fixed recording | Supplied cycle anchors in [phase.py](../gbr_4d_ums/phase.py) |
| Reliability | Three quality scores, lower limit 0.2 | Four scores including angle, lower limit 0.05 in [observations.py](../gbr_4d_ums/observations.py) |
| Surface | Reference-anchored displacements, raw phase and harmonics | Mean offset and harmonic features in [model.py](../gbr_4d_ums/model.py) |
| Data term | Expected point-to-triangle Huber loss | Symmetric nearest-point loss in [pipeline.py](../gbr_4d_ums/pipeline.py) |
| Fitting | Up to six modes, width 128, 15,000 updates | Demo explicitly sets rank 4, width 48 and 220 updates |

The standalone equation examples and the earlier demonstration serve different purposes. In the earlier trainer both factors of the global term start at zero, so the demo fit relies on the mean offset and residual branch. The separate mesh example uses nonzero spatial modes to illustrate the global term. A run of the demo cannot establish numerical agreement with the study. In particular, neither the volunteer measurements nor the comparator experiments are part of the public code.
