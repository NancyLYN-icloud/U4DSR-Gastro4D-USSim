"""A standalone PyTorch illustration of anchored GBR and its five regularisers.

The supplied modes, vertex support and tiny surface are synthetic. The two
predictor designs are illustrative choices. This newly written example does
not implement the original experimental networks, observation loss or fitting.
Run from the repository root with: python scripts/mesh_example.py
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def phase_features(phase: Tensor) -> Tensor:
    """Keep phase 1 distinct from phase 0, even though the harmonics coincide."""
    raw = phase.reshape(-1, 1)
    angles = 2 * torch.pi * raw * raw.new_tensor([1, 2, 3, 4])
    return torch.cat((raw, angles.sin(), angles.cos()), dim=1)


class AnchoredGBR(nn.Module):
    """Shared, fixed spatial modes [rank, vertices, xyz] and two trainable heads."""

    def __init__(self, reference: Tensor, modes: Tensor):
        super().__init__()
        if reference.ndim != 2 or reference.shape[1] != 3 or not len(reference):
            raise ValueError("Expected nonempty reference vertices of shape [N, 3].")
        if modes.ndim != 3 or modes.shape[1:] != reference.shape or len(modes) > 6:
            raise ValueError("Expected modes of shape [R, N, 3] with 0 <= R <= 6.")
        rms = modes.square().sum(-1).mean(-1).sqrt()
        if not torch.isfinite(rms).all() or (rms <= 0).any():
            raise ValueError("Each supplied mode must be finite and nonzero.")
        self.register_buffer("v0", reference.detach().clone())
        self.register_buffer("basis", (modes / rms[:, None, None]).detach().to(reference))
        self.global_head = nn.Linear(9, len(modes)) if len(modes) else None
        self.local_head = nn.Sequential(nn.Linear(12, 128), nn.SiLU(), nn.Linear(128, 3))
        self.to(reference)

    def forward(self, phase: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return vertices, coefficients and residuals, all in millimetres."""
        phase = phase.to(self.v0).reshape(-1)
        # Include the reference query in the same batch, even for sparse queries.
        x = phase_features(torch.cat((phase.new_zeros(1), phase)))
        vertices = self.v0.expand(len(x), -1, -1)
        local = self.local_head(torch.cat((vertices, x[:, None].expand(-1, len(self.v0), -1)), -1))
        residual = local[1:] - local[:1]
        if self.global_head is None:
            return self.v0 + residual, phase.new_empty((len(phase), 0)), residual
        raw = self.global_head(x)
        coeff = raw[1:] - raw[:1]
        displacement = torch.einsum("tr,rvc->tvc", coeff, self.basis)
        return self.v0 + displacement + residual, coeff, residual


def penalties(model: AnchoredGBR, faces: Tensor, support: Tensor) -> dict[str, Tensor]:
    """Unweighted terms on 65 nodes. Lengths are in units of 1 mm."""
    if support.shape != (len(model.v0),) or not ((support >= 0) & (support <= 1)).all():
        raise ValueError("Provide one support score in [0, 1] per vertex.")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("Expected a nonempty set of triangles.")
    # Count each undirected edge once, including edges shared by two triangles.
    pairs = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    left, right = pairs.sort(dim=1).values.unique(dim=0).unbind(1)
    h = 1 / 64
    v, a, r = model(torch.linspace(0, 1, 65, device=model.v0.device, dtype=model.v0.dtype))

    def norm2(x: Tensor) -> Tensor:
        return x.square().sum(-1)

    acc = v.new_zeros(())
    per = norm2(v[-1] - v[0]).mean()
    if a.shape[1]:  # No coefficient terms when R = 0.
        acc = (a.diff(n=2, dim=0) / h**2).square().mean()
        per = per + (a[-1] - a[0]).square().mean()
    return {
        "acc": acc,
        "per": per,
        "corr": norm2(v.diff(dim=0) / h).mean(),
        "res": norm2(r).mean() + norm2(r[:, left] - r[:, right]).mean(),
        "sup": ((1 - support) * norm2(v - model.v0)).mean(),
    }


def toy_mesh() -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Tetrahedron with a radial mode, a shear mode and varying fixed support."""
    v0 = torch.tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]],
                      dtype=torch.float64)
    faces = torch.tensor([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    shear = torch.zeros_like(v0)
    shear[:, 0] = 2 * v0[:, 1]
    return v0, faces, torch.stack((v0, shear)), v0.new_tensor([0, 0.25, 0.75, 1])


def main() -> None:
    torch.manual_seed(7)
    v0, faces, modes, support = toy_mesh()
    print("Synthetic tetrahedron with untrained predictors. No study data.")
    for rank in (2, 0):
        model = AnchoredGBR(v0, modes[:rank])
        with torch.no_grad():
            v, _, _ = model(v0.new_tensor([0, 1]))
            terms = penalties(model, faces, support)
            print(f"R={rank}, max anchor error (mm): {(v[0] - v0).abs().max():.3g}")
            print(" ".join(f"{key}={value:.6g}" for key, value in terms.items()))


if __name__ == "__main__":
    main()
