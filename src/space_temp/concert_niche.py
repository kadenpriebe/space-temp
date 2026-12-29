"""Extracted NicheDescriptor from mims-harvard/CONCERT, MIT license.
See LICENSE-CONCERT.txt. The class below is unchanged.
https://github.com/mims-harvard/CONCERT/blob/52d6ab560361fed2016ad8257a44a6b4a14e427b/models/concert_benchmark/concert_spac.py#L409-L452
"""
import torch
import torch.nn as nn
class NicheDescriptor(nn.Module):
    """Unsupervised, transferable microenvironment code (batch-local, no graph file).

    z_niche_i = pool_MLP( distance-weighted kNN mean over batch neighbors j of proj(gs_j) ,
                          proj(gs_i) ).
    Uses ONLY the content latent gs (cell-state) + spatial coords -- no labels, no precomputed
    graph -- so it summarizes "what cell states surround me" and transfers across patches/slides.
    Neighbors are taken batch-locally over coords (same pattern as _knn_smooth); for the small
    pmap slides a training batch ~ the whole slide, so this is the full neighborhood. Compact
    out_dim keeps it inspectable and overfit-resistant.
    """
    def __init__(self, gs_dim, out_dim=8, hidden=32, k=25, dispersion=False):
        super().__init__()
        self.k = int(k)
        self.dispersion = bool(dispersion)
        self.proj = nn.Linear(gs_dim, hidden)
        # dispersion adds a neighborhood 2nd-moment (std) block -> pool input grows 2H -> 3H.
        pool_in = (3 if self.dispersion else 2) * hidden
        self.pool = nn.Sequential(
            nn.Linear(pool_in, hidden), nn.ReLU(), nn.Linear(hidden, out_dim)
        )
        self.out_dim = out_dim

    def forward(self, gs, coords):
        # gs: (B, gs_dim) (detach upstream); coords: (B, 2)
        B = gs.shape[0]
        centre = self.proj(gs)                                   # (B,H)
        kk = int(min(self.k, B - 1))
        if kk < 1:
            surround = centre
            std = torch.zeros_like(centre)
        else:
            d2 = torch.cdist(coords, coords) ** 2                # (B,B)
            d2 = d2 + torch.eye(B, device=gs.device, dtype=gs.dtype) * 1e12
            dist, idx = torch.topk(d2, kk, dim=1, largest=False)  # (B,kk)
            w = 1.0 / (1.0 + dist)
            w = w / (w.sum(dim=1, keepdim=True) + 1e-8)
            neigh = centre[idx]                                   # (B,kk,H)
            surround = (w.unsqueeze(-1) * neigh).sum(dim=1)       # (B,H) neighbor mean of proj(gs)
            if self.dispersion:
                var = (w.unsqueeze(-1) * (neigh - surround.unsqueeze(1)) ** 2).sum(dim=1)
                std = torch.sqrt(var + 1e-6)                      # (B,H) neighbor dispersion
        parts = [centre, surround, std] if self.dispersion else [centre, surround]
        return self.pool(torch.cat(parts, dim=-1))
