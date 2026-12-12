"""Reciprocal two-port via a learned distributed LC lattice. Frequency unit GHz."""

import torch
from torch import nn


class Lattice(nn.Module):
    def __init__(self, enhanced=False):
        super().__init__()
        self.enhanced = enhanced
        if enhanced:
            self.dispersion = nn.Parameter(torch.zeros(5))
        self.local = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 5, 1),
        )
        if enhanced:
            self.local = nn.Sequential(
                nn.Conv2d(2, 20, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(20, 20, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(20, 20, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(20, 7, 1),
            )
        nn.init.zeros_(self.local[-1].bias)
        nn.init.normal_(self.local[-1].weight, std=0.01)
        self.scales = nn.Parameter(torch.zeros(9))
        e = torch.arange(64)
        dx = (e[:, None] % 8 - e % 8).abs()
        dy = (e[:, None] // 8 - e // 8).abs()
        p = torch.zeros(64, 2)
        p[[24, 32], 0] = 0.5
        p[[31, 39], 1] = 0.5
        self.register_buffer("ports", p)
        self.register_buffer("h", ((dx == 1) & (dy == 0)).float())
        self.register_buffer("v", ((dy == 1) & (dx == 0)).float())
        self.register_buffer("diag", ((dy == 1) & (dx == 1)).float())
        self.register_buffer("sep", ((dx == 2) & (dy == 0) | (dy == 2) & (dx == 0)).float())
        self.register_buffer("air", torch.linspace(1e4, 2e4, 64))

    @staticmethod
    def lap(w):
        return torch.diag_embed(w.sum(-1)) - w

    def forward(self, mask, f):
        b = len(mask)
        x = mask.flatten(1)
        # Tie the four mirrored orientations before the circuit solve.
        images = torch.stack((mask, 2 * self.ports.sum(-1).reshape(8, 8).expand_as(mask)), dim=1)
        flips = [(), (-1,), (-2,), (-1, -2)]
        a = self.local(torch.cat([images.flip(d) for d in flips]))
        out = torch.stack([p.flip(d) for p, d in zip(a.chunk(4), flips)]).mean(0)
        dc, lh, lv, cd, cs, *extra = (1.2 * torch.tanh(out.flatten(2))).unbind(1)
        sc = (1.2 * torch.tanh(self.scales)).exp()

        def weight(a):
            return torch.exp(0.5 * (a.unsqueeze(2) + a.unsqueeze(1)))

        live = x[:, :, None] * x[:, None, :]
        # Matrices normalized to 50 ohms and 1 GHz. Zero copper implies no branch.
        g = (self.h * weight(lh) + self.v * weight(lv)) * live * (21.0 * sc[0])
        if self.enhanced:
            # Additional positive conductance across filled corners only.
            bridge = (live * (self.h + self.v)) @ (live * (self.h + self.v))
            g = g + bridge * self.diag * weight(extra[0]) * (1.5 * torch.exp(self.dispersion[0]))
        k = self.lap(g) + torch.diag_embed((1 - x) * self.air)
        ground = 0.073 * sc[1] * dc.exp() * x + (1 - x)
        coupling = live * (
            0.0015 * self.diag * weight(cd) * sc[2] + 0.00065 * self.sep * weight(cs) * sc[3]
        )
        if self.enhanced:
            coupling = coupling + live * (self.h + self.v) * weight(extra[1]) * (
                0.001 * torch.exp(self.dispersion[1])
            )
        cap = torch.diag_embed(ground) + self.lap(coupling)
        l = torch.linalg.cholesky(cap)
        a = torch.linalg.solve_triangular(l, k, upper=False)
        a = torch.linalg.solve_triangular(l, a.transpose(1, 2), upper=False)
        lam, u = torch.linalg.eigh(a)
        ports = torch.linalg.solve_triangular(l, self.ports.expand(b, -1, -1), upper=False)
        v = u.transpose(1, 2) @ ports
        w = f.reshape(1, -1, 1)
        branch = 1j * w + 0.007 * sc[4] * w.sqrt()
        shunt = (1j + 0.005 * sc[5]) * w
        if self.enhanced:
            t = (w / 12).square()
            branch = branch * (1 + 0.15 * torch.tanh(self.dispersion[2]) * t)
            shunt = shunt * (1 + 0.15 * torch.tanh(self.dispersion[3]) * t)
        response = branch / (lam[:, None, :] + branch * shunt)
        p, q = v.unbind(-1)
        z = response @ torch.stack((p * p, p * q, q * q), -1).to(response.dtype)
        z1, zm, z2 = z.unbind(-1)
        end = 1j * f * 0.024 * sc[6]
        if self.enhanced:
            end = end * (1 + 0.25 * torch.tanh(self.dispersion[4]) * (f / 12).square())
        z1, z2 = z1 + end, z2 + end
        det = (1 + z1) * (1 + z2) - zm.square()
        line = torch.exp(-1j * 0.173 * sc[7] * f - 0.003 * sc[8] * f.sqrt())
        s = (
            torch.stack([1 - 2 * (1 + z2) / det, 2 * zm / det, 1 - 2 * (1 + z1) / det], dim=-1)
            * line[:, None]
        )
        return torch.view_as_real(s).flatten(2)
