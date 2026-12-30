# Phase-aligned 4D reconstruction of the gastric surface from tracked freehand ultrasound

**Yanan Liu**<sup>a,b</sup>, **Dongbao Yang**<sup>a</sup>, **Kuankuan Hao**<sup>a</sup>, **Jun Tian**<sup>a,*</sup>

<sup>a</sup> College of Software, Nankai University, Tianjin 300350, China<br>
<sup>b</sup> Academy for Advanced Interdisciplinary Studies, Nankai University, Tianjin 300350, China<br>
<sup>*</sup> Corresponding author [Jun Tian](mailto:jtian@nankai.edu.cn) · [ORCID](https://orcid.org/0009-0000-1431-3110)

Research materials for the manuscript prepared for *Computer Methods and Programs in Biomedicine*. The project retains its repository name, U4DSR-Gastro4D-USSim, for stable links.

[Run the examples](#run-the-examples) · [Methods](docs/METHOD.md) · [Study protocol](docs/REPRODUCTION.md) · [Request simulation data](benchmark/DATA_ACCESS.md) · [Citation](#citation)

## One probe, two recordings

A tracked probe locates each ultrasound section in space. The stomach also changes shape while the probe moves. We use a fixed antral recording to predict the contraction phase of each section in a subsequent sweep. Observations from several contractions then constrain a surface over one representative cycle.

![A fixed recording supplies timing for a tracked sweep. Phase groups constrain a deforming mesh.](assets/figures/pipeline_overview.png)

Phase-aligned observation construction (PAOC) assigns a phase and a separate contour reliability to each usable observation. The global-basis residual model (GBR) combines spatial modes shared by the mesh with local vertex corrections. We assess phase error, surface agreement and displacement separately. A contour can agree with a surface even if material points move along that surface.

## Run the examples

From the root of a checkout, use Python 3.10 or later. The timing and metric examples run with the standard library.

```bash
python3 scripts/phase_example.py
python3 scripts/metrics_example.py
python3 -m unittest discover -s tests
```

For the mesh example and the earlier end-to-end demonstration, install NumPy and PyTorch in an isolated environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/mesh_example.py
python scripts/run_demo.py
python -m unittest discover -s tests
```

| Entry point | What to inspect |
| --- | --- |
| [Phase prediction](scripts/phase_example.py) | Cycle matching, a truncated final interval, equal weighting of sweep thirds and uncertainty integration |
| [Surface and motion metrics](scripts/metrics_example.py) | Squared Chamfer distance, symmetric HD95, ASSD, temporal jitter and registered displacement error |
| [Mesh deformation](scripts/mesh_example.py) | Anchoring at phase zero, local and global displacements and the regularisation terms |
| [Earlier demonstration](scripts/run_demo.py) | A compact fit to synthetic points and a [JSON summary](demo/README.md) |

The first three examples implement selected equations on small synthetic inputs. They were written to explain the manuscript. The earlier package in [gbr_4d_ums](gbr_4d_ums/) uses a simplified fitting procedure. Neither path generates the study tables. See [implementation differences](docs/METHOD.md) before interpreting an output.

## Gastro4D-USSim

The benchmark contains 281 simulated instances. Each has four acquisition conditions, giving 1,124 instance–condition pairs. The development set contains 81 instances and the test set contains 200. Changes in motion are evaluated separately from these four acquisition conditions.

[Benchmark summary](benchmark/README.md) · [Example manifest](benchmark/manifests/example_rows.csv) · [Data access agreement](docs/Gastro4D-USSim_Data_Access_Agreement.pdf)

The complete simulation archive is distributed by request under a signed agreement. Follow the [access procedure](benchmark/DATA_ACCESS.md). The public repository excludes volunteer scans, individual participant results, comparator implementations and the full experiment runner.

## Citation

For the software, use [CITATION.cff](CITATION.cff) and record the Git commit used. The accompanying manuscript can be cited as follows until publication details are available.

```bibtex
@unpublished{liuGastricSurface,
  author = {Liu, Yanan and Yang, Dongbao and Hao, Kuankuan and Tian, Jun},
  title = {Phase-aligned {4D} reconstruction of the gastric surface from tracked freehand ultrasound},
  note = {Research manuscript},
  url = {https://github.com/NancyLYN-icloud/U4DSR-Gastro4D-USSim}
}
```

The [BSD 3-Clause License](LICENSE) covers the software. The simulation data have separate terms of use.
