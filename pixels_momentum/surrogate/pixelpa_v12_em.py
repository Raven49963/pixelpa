"""Passive C5 inference architecture for the PixelPA V12 checkpoint."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_surrogate import SWAP_S11_S22_IDX, ResSEBlock, SpectralAttention1D, SpectralResBlock1D, exact_2port_sigma_max
from train_surrogate_v4_rational import extract_copper_edge_features
from research_em_v6 import GatedFreqSpaceCrossAttention, TopoPhysicsFeatureExtractorV2


class TopoPhysicsFeatureExtractorV3(nn.Module):
    """
    100% GPU-vectorized, 100% D2-equivariant zero-parameter microwave topology extractor:
      - Inherits all 8 spatial channels + 8 global scalars from `TopoPhysicsFeatureExtractorV2`
      - Adds 4 exact Graph-Laplacian (#25) spatial channels:
          9)  r_eff_p1: exp(-R_eff(i, Port1) / 2.0) * cu   (multi-path effective resistance to Port 1)
          10) r_eff_p2: exp(-R_eff(i, Port2) / 2.0) * cu   (multi-path effective resistance to Port 2)
          11) v_harm  : exact Dirichlet harmonic voltage V(i) in [-1, 1] (Port1=+1, Port2=-1) * cu
          12) j_curr  : exact graph DC current magnitude |grad V|(i) * cu (separates series paths vs open stubs!)
      - Adds 2 strictly D2-invariant global scalars:
          9)  r_eff_12_norm: clamp(R_eff(Port1, Port2) / 5.0, 0, 2)
          10) lambda2_norm : clamp(Fiedler lambda_2(L) * 4.0, 0, 2)  (global path redundancy / choke bottleneck)
    Total output: `spatial_12ch [B, 12, 8, 8]`, `scalars_10 [B, 10]`.
    """

    def __init__(self, grid_size: int = 8):
        super().__init__()
        self.grid_size = grid_size
        self.n_nodes = grid_size * grid_size
        self.v2 = TopoPhysicsFeatureExtractorV2(grid_size=grid_size)

        # Precompute 4-connected neighbor index pairs on 8x8 grid
        src, dst = [], []
        for r in range(grid_size):
            for c in range(grid_size):
                u = r * grid_size + c
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < grid_size and 0 <= nc < grid_size:
                        src.append(u)
                        dst.append(nr * grid_size + nc)
        self.register_buffer("edge_u", torch.tensor(src, dtype=torch.long))
        self.register_buffer("edge_v", torch.tensor(dst, dtype=torch.long))

        mid = [grid_size // 2 - 1, grid_size // 2] if grid_size % 2 == 0 else [grid_size // 2]
        p1_idx = [r * grid_size + 0 for r in mid]
        p2_idx = [r * grid_size + (grid_size - 1) for r in mid]
        self.register_buffer("p1_nodes", torch.tensor(p1_idx, dtype=torch.long))
        self.register_buffer("p2_nodes", torch.tensor(p2_idx, dtype=torch.long))

        # Port incidence vectors (averaged over the 2 launch pixels per port -> strictly UD-invariant!)
        e_p1 = torch.zeros(self.n_nodes, dtype=torch.float32)
        e_p2 = torch.zeros(self.n_nodes, dtype=torch.float32)
        e_p1[p1_idx] = 1.0 / len(p1_idx)
        e_p2[p2_idx] = 1.0 / len(p2_idx)
        self.register_buffer("e_p1", e_p1)
        self.register_buffer("e_p2", e_p2)
        self.register_buffer("eye_n", torch.eye(self.n_nodes, dtype=torch.float32))
        self.register_buffer("ones_proj", torch.full((self.n_nodes, self.n_nodes), 1.0 / self.n_nodes, dtype=torch.float32))

        # Interior mask for Dirichlet harmonic solve (fix Port1=+1, Port2=-1)
        bnd_mask = torch.zeros(self.n_nodes, dtype=torch.bool)
        bnd_mask[p1_idx] = True
        bnd_mask[p2_idx] = True
        self.register_buffer("bnd_mask", bnd_mask)
        self.register_buffer("int_idx", torch.where(~bnd_mask)[0])
        self.register_buffer("bnd_idx", torch.where(bnd_mask)[0])
        v_bnd = torch.zeros(len(p1_idx) + len(p2_idx), dtype=torch.float32)
        # Map bnd_idx order -> +1 for p1, -1 for p2
        for k, nid in enumerate(self.bnd_idx.tolist()):
            v_bnd[k] = 1.0 if nid in p1_idx else -1.0
        self.register_buffer("v_bnd", v_bnd)

    @torch.no_grad()
    def forward(self, mask_b1hw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s8_v2, sc8_v2 = self.v2(mask_b1hw)
        b = mask_b1hw.shape[0]
        n = self.n_nodes
        cu_flat = (mask_b1hw > 0.5).float().reshape(b, n)  # (B, 64)

        # Edge conductances: 1.0 for copper-copper, 1e-3 background for air connectivity (strictly D2-equivariant!)
        cu_u = cu_flat[:, self.edge_u]
        cu_v = cu_flat[:, self.edge_v]
        g_e = 1e-3 + (1.0 - 1e-3) * (cu_u * cu_v)  # (B, E)

        # Assemble symmetric Laplacian L (B, 64, 64) in float32
        adj = torch.zeros((b, n, n), dtype=torch.float32, device=mask_b1hw.device)
        adj[:, self.edge_u, self.edge_v] = g_e
        deg = adj.sum(dim=-1)
        L = torch.diag_embed(deg) - adj  # (B, 64, 64), symmetric PSD

        # Exact Moore-Penrose pseudoinverse via shifted inverse: L^+ = (L + J/n)^{-1} - J/n
        J_n = self.ones_proj.unsqueeze(0)
        L_pinv = torch.linalg.inv(L + J_n) - J_n  # (B, 64, 64), exact to ~1e-6!

        # Effective resistance to Port 1 & Port 2 supernodes:
        # R_eff(i, e_p) = L^+_ii + e_p^T L^+ e_p - 2 (L^+ e_p)_i
        diag_lp = torch.diagonal(L_pinv, dim1=-2, dim2=-1)  # (B, 64)
        lp_p1 = torch.einsum("bij,j->bi", L_pinv, self.e_p1)
        lp_p2 = torch.einsum("bij,j->bi", L_pinv, self.e_p2)
        q_p1 = torch.einsum("i,bi->b", self.e_p1, lp_p1)  # (B,)
        q_p2 = torch.einsum("i,bi->b", self.e_p2, lp_p2)
        q_p12 = torch.einsum("i,bi->b", self.e_p1, lp_p2)

        r_p1 = torch.clamp(diag_lp + q_p1.unsqueeze(1) - 2.0 * lp_p1, min=0.0)
        r_p2 = torch.clamp(diag_lp + q_p2.unsqueeze(1) - 2.0 * lp_p2, min=0.0)
        r_12 = torch.clamp(q_p1 + q_p2 - 2.0 * q_p12, min=0.0)  # Port1-to-Port2 effective resistance

        r_eff_p1_map = (cu_flat * torch.exp(-r_p1 / 2.0)).view(b, 1, self.grid_size, self.grid_size)
        r_eff_p2_map = (cu_flat * torch.exp(-r_p2 / 2.0)).view(b, 1, self.grid_size, self.grid_size)

        # Exact Dirichlet harmonic potential V (Port1=+1, Port2=-1): L_ii V_i = -L_ib V_b
        L_ii = L[:, self.int_idx, :][:, :, self.int_idx]  # (B, 60, 60)
        L_ib = L[:, self.int_idx, :][:, :, self.bnd_idx]  # (B, 60, 4)
        rhs = -torch.einsum("bij,j->bi", L_ib, self.v_bnd).unsqueeze(-1)  # (B, 60, 1)
        v_int = torch.linalg.solve(L_ii + 1e-6 * torch.eye(len(self.int_idx), device=L.device).unsqueeze(0), rhs).squeeze(-1)
        v_full = torch.zeros((b, n), dtype=torch.float32, device=L.device)
        v_full[:, self.int_idx] = v_int
        v_full[:, self.bnd_idx] = self.v_bnd.unsqueeze(0).expand(b, -1)

        # Graph DC current magnitude per copper pixel: sqrt(sum_{j~i} g_ij * (V_i - V_j)^2)
        dv_sq = g_e * (v_full[:, self.edge_u] - v_full[:, self.edge_v]) ** 2  # (B, E)
        j_sq = torch.zeros((b, n), dtype=torch.float32, device=L.device)
        j_sq.scatter_add_(1, self.edge_u.unsqueeze(0).expand(b, -1), dv_sq)
        j_curr = torch.clamp(torch.sqrt(j_sq + 1e-10) * 2.0, max=2.0) * cu_flat

        v_harm_map = (v_full * cu_flat).view(b, 1, self.grid_size, self.grid_size)
        j_curr_map = j_curr.view(b, 1, self.grid_size, self.grid_size)

        # Fiedler algebraic connectivity lambda_2 of the copper subgraph Laplacian (strictly D2-invariant!)
        # Mask out air nodes by giving them huge diagonal (10.0) so smallest non-zero eigenvalue is pure copper lambda_2!
        L_cu = L + torch.diag_embed(10.0 * (1.0 - cu_flat))
        evals = torch.linalg.eigvalsh(L_cu)  # sorted ascending (B, 64)
        lam2 = torch.clamp(evals[:, 1], min=0.0)

        sc_extra = torch.stack([
            torch.clamp(r_12 / 5.0, 0.0, 2.0),
            torch.clamp(lam2 * 4.0, 0.0, 2.0),
        ], dim=1)
        spatial_12ch = torch.cat([s8_v2, r_eff_p1_map, r_eff_p2_map, v_harm_map, j_curr_map], dim=1)
        scalars_10 = torch.cat([sc8_v2, sc_extra], dim=1)
        return spatial_12ch.to(mask_b1hw.dtype), scalars_10.to(mask_b1hw.dtype)


class AdaptiveHighQPositiveRealCayleyHeadV2(nn.Module):
    """
    Upgraded Positive-Real 2x2 Admittance Cayley Head incorporating `#153` exact causal square-root
    branch-cut skin-effect dispersion terms:
      Y_skin(w) = sqrt(eps + j*w_phys) * K_1  +  (1 / sqrt(eps + j*w_phys)) * K_2,   K_1, K_2 >= 0 (PSD Cholesky)
    Both terms have Re[...] > 0 for all w_phys >= 0 -> 100% Positive-Real, 100% Causal, 100% Reciprocal,
    guaranteeing exact passivity sigma_max(S_PR) <= 1.0000 while freeing all 28 poles for true resonances!
    """

    def __init__(self, latent_dim: int, num_freqs: int = 80, num_poles: int = 28, q_max: float = 95.0):
        super().__init__()
        self.num_poles = num_poles
        self.num_freqs = num_freqs
        self.q_max = float(q_max)
        self.register_buffer("w_grid", torch.linspace(0.0, 1.0, num_freqs))

        # 6*M poles + 9 standard bg + 6 PSD skin-effect branch-cut params (K1 & K2 Cholesky)
        out_dim = 6 * num_poles + 15
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, out_dim),
        )
        nn.init.zeros_(self.mlp[-1].bias)
        nn.init.normal_(self.mlp[-1].weight, std=0.02)

    def eval_at_w(self, z: torch.Tensor, w_query: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            z = z.float()
            w_query = w_query.float()
            b = z.shape[0]
            m = self.num_poles
            raw = self.mlp(z)

            raw_dw = raw[:, :m]
            raw_alpha = raw[:, m : 2 * m]
            u = raw[:, 2 * m : 4 * m].view(b, m, 2) * 0.45
            v = raw[:, 4 * m : 6 * m].view(b, m, 2) * 0.45
            bg = raw[:, 6 * m : 6 * m + 9]
            sk = raw[:, 6 * m + 9 : 6 * m + 15]

            gaps = F.softmax(raw_dw, dim=-1)
            omega = -0.02 + 1.14 * torch.cumsum(gaps, dim=-1)
            alpha_floor = torch.clamp((omega + 0.045) / (2.0 * self.q_max), min=0.0022)
            alpha = alpha_floor + F.softplus(raw_alpha - 1.5) * 0.12

            r11 = u[..., 0] ** 2 + v[..., 0] ** 2
            r21 = u[..., 0] * u[..., 1] + v[..., 0] * v[..., 1]
            r22 = u[..., 1] ** 2 + v[..., 1] ** 2

            w = w_query.view(1, -1, 1) if w_query.dim() == 1 else w_query.unsqueeze(-1)
            a = alpha.unsqueeze(1)
            om = omega.unsqueeze(1)
            dm, dp = w - om, w + om
            den_m = a * a + dm * dm + 1e-7
            den_p = a * a + dp * dp + 1e-7

            k_re = (a / den_m + a / den_p) * 0.05
            k_im = (-dm / den_m - dp / den_p) * 0.05

            g_p11 = torch.einsum("bfm,bm->bf", k_re, r11)
            g_p21 = torch.einsum("bfm,bm->bf", k_re, r21)
            g_p22 = torch.einsum("bfm,bm->bf", k_re, r22)
            b_p11 = torch.einsum("bfm,bm->bf", k_im, r11)
            b_p21 = torch.einsum("bfm,bm->bf", k_im, r21)
            b_p22 = torch.einsum("bfm,bm->bf", k_im, r22)

            # Standard DC conductance + capacitive susceptance background
            l00 = F.softplus(bg[:, 0] - 1.5).unsqueeze(1) * 0.45 + 1e-4
            l10 = bg[:, 1].unsqueeze(1) * 0.45
            l11 = F.softplus(bg[:, 2] - 1.5).unsqueeze(1) * 0.45 + 1e-4
            c00 = F.softplus(bg[:, 3] - 1.0).unsqueeze(1) * 0.6
            c10 = bg[:, 4].unsqueeze(1) * 0.5
            c11 = F.softplus(bg[:, 5] - 1.0).unsqueeze(1) * 0.6

            # [#153] Causal Positive-Real square-root skin-effect branch cuts:
            # w_phys = (f / 11.5 GHz) = w_s + 0.5/11.5 >= 0.0435
            w_s = w.squeeze(-1)  # (1, F)
            w_phys = torch.clamp(w_s + 0.043478, min=1e-3)
            eps_br = 0.04
            r_z = torch.sqrt(eps_br * eps_br + w_phys * w_phys)
            half_th = 0.5 * torch.atan2(w_phys, torch.full_like(w_phys, eps_br))  # in (0, pi/4)
            # Branch 1: sqrt(eps + j*w_phys) = sr_re + j*sr_im  (sr_re > 0, sr_im > 0)
            sr_r = torch.sqrt(r_z)
            sr_re = sr_r * torch.cos(half_th)
            sr_im = sr_r * torch.sin(half_th)
            # Branch 2: 1 / sqrt(eps + j*w_phys) = isr_re - j*isr_im  (isr_re > 0!)
            isr_re = torch.cos(half_th) / sr_r
            isr_im = -torch.sin(half_th) / sr_r

            # PSD Cholesky factors K1 = S1 S1^T, K2 = S2 S2^T (small scale so initialization is near 0)
            s1_00 = F.softplus(sk[:, 0] - 2.5).unsqueeze(1) * 0.25
            s1_10 = torch.tanh(sk[:, 1]).unsqueeze(1) * 0.15
            s1_11 = F.softplus(sk[:, 2] - 2.5).unsqueeze(1) * 0.25
            k1_11, k1_21, k1_22 = s1_00 * s1_00, s1_00 * s1_10, s1_10 * s1_10 + s1_11 * s1_11

            s2_00 = F.softplus(sk[:, 3] - 2.5).unsqueeze(1) * 0.12
            s2_10 = torch.tanh(sk[:, 4]).unsqueeze(1) * 0.08
            s2_11 = F.softplus(sk[:, 5] - 2.5).unsqueeze(1) * 0.12
            k2_11, k2_21, k2_22 = s2_00 * s2_00, s2_00 * s2_10, s2_10 * s2_10 + s2_11 * s2_11

            g11 = l00 * l00 + g_p11 + sr_re * k1_11 + isr_re * k2_11
            g21 = l00 * l10 + g_p21 + sr_re * k1_21 + isr_re * k2_21
            g22 = l10 * l10 + l11 * l11 + g_p22 + sr_re * k1_22 + isr_re * k2_22

            b11 = b_p11 + w_s * (c00 * c00) + bg[:, 6].unsqueeze(1) * 0.8 + sr_im * k1_11 + isr_im * k2_11
            b21 = b_p21 + w_s * (c00 * c10) + bg[:, 7].unsqueeze(1) * 0.8 + sr_im * k1_21 + isr_im * k2_21
            b22 = b_p22 + w_s * (c10 * c10 + c11 * c11) + bg[:, 8].unsqueeze(1) * 0.8 + sr_im * k1_22 + isr_im * k2_22

            # Exact 2x2 Cayley map: S = (I - Y)(I + Y)^{-1}
            m11 = torch.complex(1.0 + g11, b11)
            m21 = torch.complex(g21, b21)
            m22 = torch.complex(1.0 + g22, b22)
            n11 = torch.complex(1.0 - g11, -b11)
            n21 = torch.complex(-g21, -b21)
            n22 = torch.complex(1.0 - g22, -b22)
            inv_det = 1.0 / (m11 * m22 - m21 * m21)
            s11 = (m22 * n11 - m21 * n21) * inv_det
            s21 = (-m21 * n11 + m11 * n21) * inv_det
            s22 = (-m21 * n21 + m11 * n22) * inv_det
            return torch.stack([s11.real, s11.imag, s21.real, s21.imag, s22.real, s22.imag], dim=-1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.eval_at_w(z, self.w_grid)


class CoordResNetV8C5(nn.Module):
    """Compact ~1.62M-param C5 Surrogate upgrading C4 with #25 Graph Laplacian Topo + #153 Skin-Effect PR-Cayley."""

    def __init__(
        self,
        grid_size: int = 8,
        num_freqs: int = 80,
        head_hidden: int = 160,
        head_dropout: float = 0.25,
        num_poles: int = 28,
        spec_ch: int = 96,
        q_max: float = 95.0,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_freqs = num_freqs
        self.head_hidden = head_hidden
        self.head_dropout = head_dropout
        self.num_poles = num_poles
        self.spec_ch = spec_ch
        self.q_max = q_max

        coords = torch.linspace(-1.0, 1.0, grid_size)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        port_mask = torch.zeros(grid_size, grid_size)
        mid_rows = [grid_size // 2 - 1, grid_size // 2] if grid_size % 2 == 0 else [grid_size // 2]
        for r in mid_rows:
            port_mask[r, 0] = 1.0
            port_mask[r, -1] = -1.0
        self.register_buffer("static_ch", torch.stack([xx, yy, port_mask], dim=0).unsqueeze(0))

        t = torch.linspace(0.0, 1.0, num_freqs)
        pe_list = [t, t * 2.0 - 1.0]
        for k in range(1, 21):
            ang = 2.0 * math.pi * k * t
            pe_list.append(torch.sin(ang))
            pe_list.append(torch.cos(ang))
        freq_pe = torch.stack(pe_list, dim=0).unsqueeze(0)
        self.register_buffer("freq_pe", freq_pe)
        pe_dim = freq_pe.shape[1]

        self.topo_ext = TopoPhysicsFeatureExtractorV3(grid_size=grid_size)

        # Input channels: 1 mask + 3 edge + 12 topo_v3 + 3 static = 19 channels (vs 15 in C4)
        self.stem = nn.Sequential(
            nn.Conv2d(19, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            ResSEBlock(48, 64, dilation=1, dropout=0.10),
            ResSEBlock(64, 80, dilation=2, dropout=0.14),
            ResSEBlock(80, 96, dilation=1, dropout=0.18),
            ResSEBlock(96, 96, dilation=2, dropout=0.18),
            ResSEBlock(96, 96, dilation=1, dropout=0.14),
        )
        self.spatial_token_proj = nn.Sequential(
            nn.Conv2d(96, spec_ch, kernel_size=1, bias=False),
            nn.GroupNorm(8, spec_ch),
            nn.SiLU(),
            nn.Dropout2d(0.18),
        )
        self.reduce = nn.Sequential(
            nn.Conv2d(96, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        flat_dim = 16 * grid_size * grid_size + 10  # 1034 (vs 1032 in C4)
        self.spatial_proj = nn.Sequential(
            nn.Linear(flat_dim, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.SiLU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.SiLU(),
        )

        self.pr_cayley_head = AdaptiveHighQPositiveRealCayleyHeadV2(
            head_hidden, num_freqs=num_freqs, num_poles=num_poles, q_max=q_max,
        )

        self.spec_in = nn.Sequential(
            nn.Conv1d(head_hidden + pe_dim + 6, spec_ch, kernel_size=1, bias=False),
            nn.GroupNorm(8, spec_ch),
            nn.SiLU(),
        )
        self.xattn = GatedFreqSpaceCrossAttention(spec_ch, num_heads=4, dropout=0.20)
        self.spec_blocks = nn.ModuleList([
            SpectralResBlock1D(spec_ch, head_hidden, dilation=1, dropout=0.14),
            SpectralResBlock1D(spec_ch, head_hidden, dilation=2, dropout=0.14),
            SpectralResBlock1D(spec_ch, head_hidden, dilation=4, dropout=0.12),
            SpectralResBlock1D(spec_ch, head_hidden, dilation=1, dropout=0.0),
        ])
        self.spec_attn1 = SpectralAttention1D(spec_ch, num_heads=4, dropout=0.12)
        self.spec_attn2 = SpectralAttention1D(spec_ch, num_heads=4, dropout=0.12)
        self.spec_out = nn.Conv1d(spec_ch, 6, kernel_size=1)
        nn.init.normal_(self.spec_out.weight, std=0.02)
        nn.init.zeros_(self.spec_out.bias)

    def encode_spatial(self, mask: torch.Tensor, precomputed_topo=None):
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        b = mask.shape[0]
        edge_f = extract_copper_edge_features(mask)
        if precomputed_topo is not None:
            topo_12ch, topo_sc = precomputed_topo
        else:
            topo_12ch, topo_sc = self.topo_ext(mask)
        x = torch.cat([mask, edge_f, topo_12ch, self.static_ch.expand(b, -1, -1, -1)], dim=1)
        fmap = self.blocks(self.stem(x))
        sp_tok = self.spatial_token_proj(fmap).flatten(2).transpose(1, 2)
        z = self.spatial_proj(torch.cat([self.reduce(fmap).flatten(1), topo_sc], dim=1))
        return z, sp_tok

    def _decode_residual_80(self, z: torch.Tensor, sp_tok: torch.Tensor, s_pr: torch.Tensor) -> torch.Tensor:
        b = z.shape[0]
        z_seq = z.unsqueeze(-1).expand(-1, -1, self.num_freqs)
        h = torch.cat([z_seq, self.freq_pe.expand(b, -1, -1), s_pr.transpose(1, 2).to(z.dtype)], dim=1)
        h = self.spec_in(h)
        h = self.spec_blocks[0](h, z)
        h = self.xattn(h, sp_tok)
        h = self.spec_blocks[1](h, z)
        h = self.spec_attn1(h)
        h = self.spec_blocks[2](h, z)
        h = self.spec_attn2(h)
        h = self.spec_blocks[3](h, z)
        return self.spec_out(h).transpose(1, 2).float()

    def forward(self, mask: torch.Tensor, return_raw: bool = False, return_pr: bool = False, precomputed_topo=None):
        z, sp_tok = self.encode_spatial(mask, precomputed_topo=precomputed_topo)
        s_pr = self.pr_cayley_head(z)
        delta_80 = self._decode_residual_80(z, sp_tok, s_pr)
        s_raw = s_pr + delta_80
        sig_raw = exact_2port_sigma_max(s_raw)
        s_passive = s_raw / torch.clamp(sig_raw, min=1.0).unsqueeze(-1)
        if return_pr:
            return s_passive, sig_raw, s_pr
        if return_raw:
            return s_passive, sig_raw
        return s_passive

    def forward_with_dense(
        self,
        mask: torch.Tensor,
        w_dense: torch.Tensor,
        lo_idx: torch.Tensor,
        hi_idx: torch.Tensor,
        alpha_interp: torch.Tensor,
        precomputed_topo=None,
    ):
        z, sp_tok = self.encode_spatial(mask, precomputed_topo=precomputed_topo)
        s_pr = self.pr_cayley_head(z)
        delta_80 = self._decode_residual_80(z, sp_tok, s_pr)
        s_raw = s_pr + delta_80
        sig_raw = exact_2port_sigma_max(s_raw)
        s_passive = s_raw / torch.clamp(sig_raw, min=1.0).unsqueeze(-1)

        s_pr_dense = self.pr_cayley_head.eval_at_w(z, w_dense)
        a = alpha_interp.view(1, -1, 1)
        delta_dense = (1.0 - a) * delta_80[:, lo_idx, :] + a * delta_80[:, hi_idx, :]
        s_dense_raw = s_pr_dense + delta_dense
        sig_dense = exact_2port_sigma_max(s_dense_raw)
        s_dense_passive = s_dense_raw / torch.clamp(sig_dense, min=1.0).unsqueeze(-1)
        return s_passive, sig_raw, s_pr, s_dense_passive, s_pr_dense
