# Evaluation protocol and scope of reproduction

## Check the public examples

Run the [commands in the README](../README.md#run-the-examples) from the repository root. The examples use synthetic inputs. No archive, volunteer data or GPU is needed. The tests exercise individual mathematical properties. The mesh tests require PyTorch. The demonstration writes a local JSON summary under `demo/outputs/`.

## Data and analysis units

| Study component | Unit | Comparison |
| --- | --- | --- |
| Development | 81 simulated instances | Hyperparameter selection and refitted ablations |
| Main simulation | 200 test instances | Clean, alternate frames, pose noise and image noise, paired within instance |
| Additional motion experiments | Matched simulated observations | Variable cycles, asynchronous local contractions and uncompensated drift |
| Independent timing test | Common eligible frames within a sweep | Circular phase error for each third of elapsed time, followed by an equal-weight mean |
| In vivo pilot | One acquisition | Qualitative inspection only |
| Volunteer analysis | Eight participants with two scans each | Average scans within person before comparing methods |

The nominal simulation uses 540 monitoring frames over 180 seconds and 9,000 sweep frames over 900 seconds. The four acquisition conditions give 324 development and 800 test pairs. The three motion experiments are separate. Counting every condition as an independent subject would overstate the sample size.

## Fitting settings reported in the manuscript

The initial field is sampled on a 72 × 72 × 72 grid. The fit uses up to 3,000 contour points per phase, 15,000 Adam updates per acquisition and an initial learning rate of 0.001. The model uses up to six global modes, a hidden width of 128 and four harmonic pairs. Seven quadrature nodes apply to each frame. The regularisation grid has 64 intervals per cycle. These settings describe the research method, not defaults for the small demonstration.

## Read the metrics

- Squared Chamfer distance adds both directed mean squared distances (mm²). Average symmetric surface distance averages the two unsquared means (mm).
- HD95 takes the larger directed 95th percentile (mm). Dice uses filled meshes on a common 2 mm isotropic grid.
- Temporal jitter is the population standard deviation of distances between consecutive surfaces, excluding the closing step. A static prediction has zero jitter.
- Displacement endpoint error compares material displacements after a single reference registration. It excludes the zero-displacement reference phase. Independent per-phase fits lack the correspondence needed for this endpoint.
- The volunteer analysis compares held-out planar contours and discrepancies in fixed-plane contraction index. The common 6 mm coverage measure pools phases. It cannot establish agreement on unobserved regions.

## What a full rerun requires

Request the simulation archive through [dataset access](../benchmark/DATA_ACCESS.md). To audit a paired comparison, retain the split, source anatomy, instance and condition identifiers, common frame eligibility, configuration, software revision, seeds and reference registration. Per-method standard deviations alone do not give the uncertainty of a paired difference.

This checkout does not contain the full fitting and evaluation harness, comparator implementations, per-instance result logs or any volunteer scans. The public scripts are designed to check formulas and illustrate data flow. Archive access covers the material described in the data agreement.
