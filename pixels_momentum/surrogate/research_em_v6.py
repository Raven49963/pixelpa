"""Passive C2/C3 model architectures."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from train_surrogate import ResSEBlock, SpectralAttention1D, SpectralResBlock1D, exact_2port_sigma_max
from train_surrogate_v4_rational import extract_copper_edge_features


class TopoPhysicsFeatureExtractorV2(nn.Module):
    """
    100% GPU-vectorized, 100% D2-equivariant 8x8 microwave topology extractor (8 spatial ch + 8 global scalars):
      - enclosed_cavity, slot_conf, h_gap_couple, v_gap_couple, geo4_p1, geo4_p2, geo8_p1, geo8_p2
    """

    def __init__(self, grid_size: int = 8):
        super().__init__()
        self.grid_size = grid_size
        self.register_buffer(
            "cross_kernel",
            torch.tensor([[[[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]]]], dtype=torch.float32),
        )
        self.register_buffer("box8_kernel", torch.ones(1, 1, 3, 3, dtype=torch.float32))
        border = torch.zeros(1, 1, grid_size, grid_size, dtype=torch.float32)
        border[:, :, 0, :] = 1.0; border[:, :, -1, :] = 1.0
        border[:, :, :, 0] = 1.0; border[:, :, :, -1] = 1.0
        self.register_buffer("border_mask", border)

        p1 = torch.zeros(1, 1, grid_size, grid_size, dtype=torch.float32)
        p2 = torch.zeros(1, 1, grid_size, grid_size, dtype=torch.float32)
        mid = [grid_size // 2 - 1, grid_size // 2] if grid_size % 2 == 0 else [grid_size // 2]
        for r in mid:
            p1[:, :, r, 0] = 1.0
            p2[:, :, r, -1] = 1.0
        self.register_buffer("p1_seed", p1)
        self.register_buffer("p2_seed", p2)

    @torch.no_grad()
    def _dilate(self, x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        return (F.conv2d(x, kernel, padding=1) > 0.5).float()

    @torch.no_grad()
    def _geodesic_bfs(self, cu: torch.Tensor, seed: torch.Tensor, kernel: torch.Tensor, max_steps: int = 22) -> torch.Tensor:
        front = cu * seed
        dist = torch.full_like(cu, float(max_steps + 2))
        dist = torch.where(front > 0.5, torch.zeros_like(dist), dist)
        for step in range(1, max_steps + 1):
            nxt = cu * self._dilate(front, kernel)
            newly = (nxt > 0.5) & (dist > float(step))
            dist = torch.where(newly, torch.full_like(dist, float(step)), dist)
            front = nxt
        return dist

    @torch.no_grad()
    def forward(self, mask_b1hw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cu = (mask_b1hw > 0.5).float()
        air = 1.0 - cu

        # 1) Enclosed resonant cavity & narrow-slot confinement
        ext = air * self.border_mask
        for _ in range(14):
            ext = air * self._dilate(ext, self.cross_kernel)
        enclosed_cavity = air * (1.0 - ext)
        nb_cu = F.conv2d(cu, self.cross_kernel, padding=1) - cu
        slot_conf = air * torch.clamp((nb_cu - 1.0) / 3.0, min=0.0, max=1.0)

        # 2) DRC-valid 1-pixel horizontal & vertical parallel coupled-line air gaps (strictly D2-equivariant!)
        pad_x = F.pad(cu, (1, 1, 0, 0), mode="constant", value=0.0)
        h_gap = air * pad_x[:, :, :, :-2] * pad_x[:, :, :, 2:]  # copper on left & right of air pixel
        pad_y = F.pad(cu, (0, 0, 1, 1), mode="constant", value=0.0)
        v_gap = air * pad_y[:, :, :-2, :] * pad_y[:, :, 2:, :]  # copper above & below air pixel

        # 3) 4-conn & 8-conn port geodesic distances
        d4_p1 = self._geodesic_bfs(cu, self.p1_seed, self.cross_kernel, max_steps=22)
        d4_p2 = self._geodesic_bfs(cu, self.p2_seed, self.cross_kernel, max_steps=22)
        d8_p1 = self._geodesic_bfs(cu, self.p1_seed, self.box8_kernel, max_steps=16)
        d8_p2 = self._geodesic_bfs(cu, self.p2_seed, self.box8_kernel, max_steps=16)

        geo4_p1 = cu * torch.exp(-d4_p1 / 6.0)
        geo4_p2 = cu * torch.exp(-d4_p2 / 6.0)
        geo8_p1 = cu * torch.exp(-d8_p1 / 5.0)
        geo8_p2 = cu * torch.exp(-d8_p2 / 5.0)

        spatial_8ch = torch.cat([enclosed_cavity, slot_conf, h_gap, v_gap, geo4_p1, geo4_p2, geo8_p1, geo8_p2], dim=1)

        # 4) 8 strictly D2-invariant global topology scalars
        cu_ratio = cu.mean(dim=(1, 2, 3))
        cavity_ratio = enclosed_cavity.mean(dim=(1, 2, 3))
        has_cavity = (enclosed_cavity.sum(dim=(1, 2, 3)) > 0.5).float()
        slot_ratio = slot_conf.mean(dim=(1, 2, 3))
        gap_ratio = (h_gap + v_gap).mean(dim=(1, 2, 3))
        p2_mask = self.p2_seed.expand_as(d4_p1) > 0.5
        d4_p1_p2 = torch.where(p2_mask, d4_p1, torch.full_like(d4_p1, 24.0)).amin(dim=(1, 2, 3))
        d8_p1_p2 = torch.where(p2_mask, d8_p1, torch.full_like(d8_p1, 18.0)).amin(dim=(1, 2, 3))
        elec_len4 = torch.clamp(d4_p1_p2 / 16.0, 0.0, 2.0)
        elec_len8 = torch.clamp(d8_p1_p2 / 12.0, 0.0, 2.0)
        loop_excess = (cu * torch.clamp((d4_p1 + d4_p2 - d4_p1_p2.view(-1, 1, 1, 1)) / 10.0, min=0.0)).mean(dim=(1, 2, 3))

        scalars = torch.stack([cu_ratio, cavity_ratio, has_cavity, slot_ratio, gap_ratio, elec_len4, elec_len8, loop_excess], dim=1)
        return spatial_8ch, scalars


class AdaptiveHighQPositiveRealCayleyHead(nn.Module):
    """[P0 + P2] Frequency-Adaptive High-Q Positive-Real 2x2 Admittance Pole-Residue -> Exact Cayley S-Parameter Head."""

    def __init__(self, latent_dim: int, num_freqs: int = 80, num_poles: int = 24, q_max: float = 85.0):
        super().__init__()
        self.num_poles = num_poles
        self.num_freqs = num_freqs
        self.q_max = float(q_max)
        self.register_buffer("w_grid", torch.linspace(0.0, 1.0, num_freqs))

        out_dim = 6 * num_poles + 9
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, out_dim),
        )
        nn.init.zeros_(self.mlp[-1].bias)
        nn.init.normal_(self.mlp[-1].weight, std=0.02)

    def eval_at_w(self, z: torch.Tensor, w_query: torch.Tensor) -> torch.Tensor:
        """Exact fp32 causal Positive-Real Cayley evaluation at arbitrary normalized frequencies w=(f-0.5G)/11.5G."""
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
            bg = raw[:, 6 * m :]

            gaps = F.softmax(raw_dw, dim=-1)
            omega = -0.02 + 1.14 * torch.cumsum(gaps, dim=-1)  # ~0.27 - 13.4 GHz
            alpha_floor = torch.clamp((omega + 0.045) / (2.0 * self.q_max), min=0.0018)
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

            l00 = F.softplus(bg[:, 0] - 1.5).unsqueeze(1) * 0.45 + 1e-4
            l10 = bg[:, 1].unsqueeze(1) * 0.45
            l11 = F.softplus(bg[:, 2] - 1.5).unsqueeze(1) * 0.45 + 1e-4
            g11 = l00 * l00 + g_p11
            g21 = l00 * l10 + g_p21
            g22 = l10 * l10 + l11 * l11 + g_p22

            c00 = F.softplus(bg[:, 3] - 1.0).unsqueeze(1) * 0.6
            c10 = bg[:, 4].unsqueeze(1) * 0.5
            c11 = F.softplus(bg[:, 5] - 1.0).unsqueeze(1) * 0.6
            w_s = w.squeeze(-1)
            b11 = b_p11 + w_s * (c00 * c00) + bg[:, 6].unsqueeze(1) * 0.8
            b21 = b_p21 + w_s * (c00 * c10) + bg[:, 7].unsqueeze(1) * 0.8
            b22 = b_p22 + w_s * (c10 * c10 + c11 * c11) + bg[:, 8].unsqueeze(1) * 0.8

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


class GatedFreqSpaceCrossAttention(nn.Module):
    """[P2] Residual-gated Cross-Attention from 80 frequency queries to 64 spatial (8x8) pixel tokens."""

    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.16):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.xattn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        # Zero-init residual gates prevent early overfitting while unlocking spatial-frequency focus cleanly
        self.gate_attn = nn.Parameter(torch.zeros(1))
        self.gate_ffn = nn.Parameter(torch.zeros(1))

    def forward(self, h_bcf: torch.Tensor, spatial_bnc: torch.Tensor) -> torch.Tensor:
        q = h_bcf.transpose(1, 2)
        out, _ = self.xattn(self.norm_q(q), self.norm_kv(spatial_bnc), self.norm_kv(spatial_bnc), need_weights=False)
        q = q + torch.tanh(self.gate_attn) * out
        q = q + torch.tanh(self.gate_ffn) * self.ffn(self.norm_ff(q))
        return q.transpose(1, 2)


class CoordResNetV6PhysXAttn(nn.Module):
    """v6: 15-ch TopoV2 (Cavity+Slot+HGap+VGap+4/8-Geodesic) + Gated Freq-Space XAttn + High-Q PR-Cayley."""

    def __init__(
        self,
        grid_size: int = 8,
        num_freqs: int = 80,
        head_hidden: int = 256,
        head_dropout: float = 0.14,
        num_poles: int = 24,
        spec_ch: int = 160,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_freqs = num_freqs
        self.head_hidden = head_hidden
        self.head_dropout = head_dropout
        self.num_poles = num_poles
        self.spec_ch = spec_ch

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

        self.topo_ext = TopoPhysicsFeatureExtractorV2(grid_size=grid_size)

        # 15 input channels: mask(1) + edge/conn(3) + topo_v2(8) + static(3)
        self.stem = nn.Sequential(
            nn.Conv2d(15, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            ResSEBlock(64, 80, dilation=1, dropout=0.05),
            ResSEBlock(80, 112, dilation=2, dropout=0.06),
            ResSEBlock(112, 144, dilation=1, dropout=0.07),
            ResSEBlock(144, 160, dilation=2, dropout=0.07),
            ResSEBlock(160, 160, dilation=1, dropout=0.05),
        )
        self.spatial_token_proj = nn.Sequential(
            nn.Conv2d(160, spec_ch, kernel_size=1, bias=False),
            nn.GroupNorm(8, spec_ch),
            nn.SiLU(),
            nn.Dropout2d(0.10),
        )
        self.reduce = nn.Sequential(
            nn.Conv2d(160, 28, kernel_size=1, bias=False),
            nn.BatchNorm2d(28),
            nn.SiLU(),
        )
        flat_dim = 28 * grid_size * grid_size + 8
        self.spatial_proj = nn.Sequential(
            nn.Linear(flat_dim, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.SiLU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.SiLU(),
        )

        self.pr_cayley_head = AdaptiveHighQPositiveRealCayleyHead(head_hidden, num_freqs=num_freqs, num_poles=num_poles)

        self.spec_in = nn.Sequential(
            nn.Conv1d(head_hidden + pe_dim + 6, spec_ch, kernel_size=1, bias=False),
            nn.GroupNorm(8, spec_ch),
            nn.SiLU(),
        )
        self.xattn = GatedFreqSpaceCrossAttention(spec_ch, num_heads=4, dropout=0.16)
        self.spec_blocks = nn.ModuleList([
            SpectralResBlock1D(spec_ch, head_hidden, dilation=1, dropout=head_dropout * 0.7),
            SpectralResBlock1D(spec_ch, head_hidden, dilation=2, dropout=head_dropout * 0.7),
            SpectralResBlock1D(spec_ch, head_hidden, dilation=4, dropout=head_dropout * 0.6),
            SpectralResBlock1D(spec_ch, head_hidden, dilation=1, dropout=0.0),
        ])
        self.spec_attn1 = SpectralAttention1D(spec_ch, num_heads=4, dropout=head_dropout * 0.6)
        self.spec_attn2 = SpectralAttention1D(spec_ch, num_heads=4, dropout=head_dropout * 0.6)
        self.spec_out = nn.Conv1d(spec_ch, 6, kernel_size=1)
        nn.init.normal_(self.spec_out.weight, std=0.02)
        nn.init.zeros_(self.spec_out.bias)

    def encode_spatial(self, mask: torch.Tensor, precomputed_topo=None):
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        b = mask.shape[0]
        edge_f = extract_copper_edge_features(mask)
        if precomputed_topo is not None:
            topo_8ch, topo_sc = precomputed_topo
        else:
            topo_8ch, topo_sc = self.topo_ext(mask)
        x = torch.cat([mask, edge_f, topo_8ch, self.static_ch.expand(b, -1, -1, -1)], dim=1)
        fmap = self.blocks(self.stem(x))
        sp_tok = self.spatial_token_proj(fmap).flatten(2).transpose(1, 2)  # (B, 64, spec_ch)
        z = self.spatial_proj(torch.cat([self.reduce(fmap).flatten(1), topo_sc], dim=1))
        return z, sp_tok

    def forward_pr_extrap(self, mask: torch.Tensor, freq_hz_query: torch.Tensor) -> torch.Tensor:
        z, _ = self.encode_spatial(mask)
        w_q = (freq_hz_query - 0.5e9) / 11.5e9
        return self.pr_cayley_head.eval_at_w(z, w_q)

    def forward(self, mask: torch.Tensor, return_raw: bool = False, return_pr: bool = False, precomputed_topo=None):
        b = mask.shape[0]
        z, sp_tok = self.encode_spatial(mask, precomputed_topo=precomputed_topo)
        s_pr = self.pr_cayley_head(z)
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
        s_raw = s_pr + self.spec_out(h).transpose(1, 2).float()
        sig_raw = exact_2port_sigma_max(s_raw)
        s_passive = s_raw / torch.clamp(sig_raw, min=1.0).unsqueeze(-1)
        if return_pr:
            return s_passive, sig_raw, s_pr
        if return_raw:
            return s_passive, sig_raw
        return s_passive
