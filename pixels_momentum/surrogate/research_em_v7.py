"""C4 architecture and complex-mean ensemble prediction."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_surrogate import (
    SWAP_S11_S22_IDX,
    ResSEBlock,
    SpectralAttention1D,
    SpectralResBlock1D,
    exact_2port_sigma_max,
)
from train_surrogate_v4_rational import extract_copper_edge_features
from research_em_v6 import (
    AdaptiveHighQPositiveRealCayleyHead,
    GatedFreqSpaceCrossAttention,
    TopoPhysicsFeatureExtractorV2,
)


class CoordResNetV7Compact(nn.Module):
    """Compact spatial-spectral surrogate with a continuous-frequency rational head."""

    def __init__(
        self,
        grid_size: int = 8,
        num_freqs: int = 80,
        head_hidden: int = 160,
        head_dropout: float = 0.25,
        num_poles: int = 28,
        spec_ch: int = 96,
        q_max: float = 110.0,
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

        self.topo_ext = TopoPhysicsFeatureExtractorV2(grid_size=grid_size)

        # Compact 2D Spatial Encoder (-67% params vs v6 -> structurally chokes binary-mask memorization!)
        self.stem = nn.Sequential(
            nn.Conv2d(15, 48, kernel_size=3, padding=1, bias=False),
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
        flat_dim = 16 * grid_size * grid_size + 8  # 1032 (vs 1800 in v6)
        self.spatial_proj = nn.Sequential(
            nn.Linear(flat_dim, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.SiLU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.SiLU(),
        )

        # High-Q Continuous-Frequency Analytical PR-Cayley Pole-Residue Head (28 poles, Q up to 110!)
        self.pr_cayley_head = AdaptiveHighQPositiveRealCayleyHead(
            head_hidden, num_freqs=num_freqs, num_poles=num_poles, q_max=q_max,
        )

        # 1D Spectral Residual Refinement Decoder (same expressivity, moderate regularization)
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
            topo_8ch, topo_sc = precomputed_topo
        else:
            topo_8ch, topo_sc = self.topo_ext(mask)
        x = torch.cat([mask, edge_f, topo_8ch, self.static_ch.expand(b, -1, -1, -1)], dim=1)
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
        """
        Jointly evaluates:
          1) Full 80-pt spectrum (`s_passive`, `sig_raw`, `s_pr`)
          2) Continuous 25-MHz dense band-edge spectrum (`s_dense_passive`, `s_pr_dense`):
               S_dense = PassiveProj( s_pr.eval_at_w(z, w_dense) + Interp_80_to_65(delta_80) )
             Directly trains the 28 continuous analytical PR-Cayley poles on true 25-MHz notches!
        """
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


@torch.no_grad()
def predict_single_tta_plain(model: nn.Module, x: torch.Tensor, use_tta: bool = True) -> torch.Tensor:
    """Unbiased 4x D2 TTA using exact Plain Complex Mean + exact 2x2 passive projection (ZERO RMS energy inflation!)."""
    if not use_tta:
        return model(x)
    swap = torch.tensor(SWAP_S11_S22_IDX, device=x.device)
    y0 = model(x)
    y1 = model(torch.flip(x, dims=[-2]))
    y2 = model(torch.flip(x, dims=[-1]))[..., swap]
    y3 = model(torch.flip(x, dims=[-2, -1]))[..., swap]
    s_mean = 0.25 * (y0 + y1 + y2 + y3)
    sig = exact_2port_sigma_max(s_mean)
    return s_mean / torch.clamp(sig / 0.99985, min=1.0).unsqueeze(-1)


@torch.no_grad()
def predict_single_dense_tta_plain(
    model: CoordResNetV7Compact,
    x: torch.Tensor,
    w_dense: torch.Tensor,
    lo_idx: torch.Tensor,
    hi_idx: torch.Tensor,
    alpha_interp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns unbiased Plain-Complex-Mean 4x D2 TTA predictions on BOTH 80-pt grid AND 65-pt dense 25-MHz grid!"""
    swap = torch.tensor(SWAP_S11_S22_IDX, device=x.device)
    s80_list, sd_list = [], []
    for x_aug, do_swap in (
        (x, False),
        (torch.flip(x, dims=[-2]), False),
        (torch.flip(x, dims=[-1]), True),
        (torch.flip(x, dims=[-2, -1]), True),
    ):
        s80, _, _, sd, _ = model.forward_with_dense(x_aug, w_dense, lo_idx, hi_idx, alpha_interp)
        if do_swap:
            s80 = s80[..., swap]
            sd = sd[..., swap]
        s80_list.append(s80)
        sd_list.append(sd)
    s80_m = torch.stack(s80_list, dim=0).mean(dim=0)
    sd_m = torch.stack(sd_list, dim=0).mean(dim=0)
    s80_m = s80_m / torch.clamp(exact_2port_sigma_max(s80_m) / 0.99985, min=1.0).unsqueeze(-1)
    sd_m = sd_m / torch.clamp(exact_2port_sigma_max(sd_m) / 0.99985, min=1.0).unsqueeze(-1)
    return s80_m, sd_m


@torch.no_grad()
def predict_v7_ensemble_plain(
    models: list[CoordResNetV7Compact],
    x_np: np.ndarray,
    device: torch.device,
    dense_cfg: tuple | None = None,
    batch_size: int = 64,
):
    """
    Unbiased Plain-Complex-Mean 4x-TTA Deep Ensemble prediction for CoordResNetV7Compact.
    If `dense_cfg = (w_dense, lo_idx, hi_idx, alpha_interp)` is provided, returns `(s80_mean, s80_std, sd_mean, sd_std)`.
    Otherwise returns `(s80_mean, s80_std)`.
    """
    x_t = torch.from_numpy(x_np.astype(np.float32))
    per_80, per_d = [], []
    for m in models:
        m.eval()
        c80, cd = [], []
        for i in range(0, len(x_t), batch_size):
            xb = x_t[i : i + batch_size].to(device)
            if dense_cfg is not None:
                s80, sd = predict_single_dense_tta_plain(m, xb, *dense_cfg)
                c80.append(s80.cpu())
                cd.append(sd.cpu())
            else:
                c80.append(predict_single_tta_plain(m, xb, use_tta=True).cpu())
        per_80.append(torch.cat(c80, dim=0))
        if dense_cfg is not None:
            per_d.append(torch.cat(cd, dim=0))

    st80 = torch.stack(per_80, dim=0)
    m80 = st80.mean(dim=0)
    m80 = m80 / torch.clamp(exact_2port_sigma_max(m80) / 0.99985, min=1.0).unsqueeze(-1)
    u80 = st80.std(dim=0, unbiased=False)
    if dense_cfg is None:
        return m80, u80

    std_d = torch.stack(per_d, dim=0)
    md = std_d.mean(dim=0)
    md = md / torch.clamp(exact_2port_sigma_max(md) / 0.99985, min=1.0).unsqueeze(-1)
    ud = std_d.std(dim=0, unbiased=False)
    return m80, u80, md, ud
