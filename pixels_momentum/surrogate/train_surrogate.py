# -*- coding: utf-8 -*-
r"""
CG2H40010F 像素化 PA 匹配网络 2D-CoordResNet + 1D-Spectral 精确无源集成代理模型训练脚本。

v2 核心升级（针对 600 组实测诊断修复）：
  1. 架构级精确无源投影层 (Exact Passive Projection):
     取消 tanh 饱和畸变，改为可微 2×2 谱范数精确投影 s_out = s_raw / clamp(sigma_max(s_raw), min=1.0)，
     数学保证所有频点、所有分布外 GA 候选 100% 满足无源能量守恒 (max_sv <= 1.0000, viol = 0.0%)！
  2. 2D 空间编码器 + 1D 频域卷积解码器 (Spatial-Spectral Architecture):
     用频域位置编码 + 多尺度空洞 1D 残差卷积替代臃肿扁平 Linear(512->480)，大幅抑制过拟合并显著提升
     2–4 GHz 与 4–12 GHz 谐振拟合精度。
  3. 严格零泄露划分 + 4× 精确物理对称增广 + 推理期 4× TTA 等变平均 + 3 成员 Deep Ensemble。
  4. 修复可视化配色 bug（浅灰=空介质 0，铜橙色=铺铜 1，叠加网格线与 P1/P2 馈电标记）。
"""

from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ===================== 1. 物理工具与防泄露 4× 增广 =====================

SWAP_S11_S22_IDX = np.array([4, 5, 2, 3, 0, 1], dtype=np.int64)
COPPER_CMAP = ListedColormap(["#f3f4f6", "#c26d27"])  # 0=浅灰空基板, 1=铜色金属


def draw_pixel_layout(ax, mask: np.ndarray, title: str = ""):
    """统一正确的像素版图绘图：浅灰=空气(0)，铜橙=铜皮(1)，带左右馈线标记。"""
    n = mask.shape[0]
    ax.imshow(mask, origin="lower", cmap=COPPER_CMAP, vmin=0, vmax=1)
    mid = (n - 1) / 2.0
    ax.add_patch(Rectangle((-1.2, mid - 0.35), 0.72, 0.70, facecolor="#7c2d12", edgecolor="none"))
    ax.add_patch(Rectangle((n - 0.52, mid - 0.35), 0.72, 0.70, facecolor="#7c2d12", edgecolor="none"))
    ax.set_xlim(-1.25, n + 0.25)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=0.6, alpha=0.8)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, fontsize=9)


def canonical_d2_key(mask: np.ndarray) -> bytes:
    return min(
        mask.tobytes(),
        mask[::-1, :].tobytes(),
        mask[:, ::-1].tobytes(),
        mask[::-1, ::-1].tobytes(),
    )


def augment_d2_4x(pixels: np.ndarray, s6: np.ndarray, weights: np.ndarray):
    p_id = pixels
    p_ud = pixels[:, ::-1, :].copy()
    p_lr = pixels[:, :, ::-1].copy()
    p_180 = pixels[:, ::-1, ::-1].copy()

    s_id = s6
    s_ud = s6.copy()
    s_lr = s6[:, :, SWAP_S11_S22_IDX].copy()
    s_180 = s6[:, :, SWAP_S11_S22_IDX].copy()

    out_p = np.concatenate([p_id, p_ud, p_lr, p_180], axis=0)
    out_s = np.concatenate([s_id, s_ud, s_lr, s_180], axis=0)
    out_w = np.concatenate([weights, weights, weights, weights], axis=0)
    return out_p, out_s, out_w


def stratified_d2_split(pixels: np.ndarray, seed: int = 2026, val_ratio: float = 0.1, test_ratio: float = 0.1):
    rng = np.random.default_rng(seed)
    groups = {}
    for i, m in enumerate(pixels):
        groups.setdefault(canonical_d2_key(m), []).append(i)

    group_list = list(groups.values())
    group_fills = np.array([pixels[g[0]].mean() for g in group_list])
    order = np.argsort(group_fills)
    n_bins = min(5, max(1, len(group_list) // 10))
    bins = np.array_split(order, n_bins)

    train_idx, val_idx, test_idx = [], [], []
    for b in bins:
        b = b.copy()
        rng.shuffle(b)
        n_b = len(b)
        n_test = max(1, int(round(n_b * test_ratio))) if n_b >= 5 else 0
        n_val = max(1, int(round(n_b * val_ratio))) if n_b >= 5 else 0
        for gi in b[:n_test]:
            test_idx.extend(group_list[gi])
        for gi in b[n_test:n_test + n_val]:
            val_idx.extend(group_list[gi])
        for gi in b[n_test + n_val:]:
            train_idx.extend(group_list[gi])

    return (
        np.array(sorted(train_idx), dtype=np.int64),
        np.array(sorted(val_idx), dtype=np.int64),
        np.array(sorted(test_idx), dtype=np.int64),
    )


def load_dataset(data_path: Path, pixels_path: Path = None, sparams_path: Path = None):
    if data_path is not None and data_path.exists():
        with np.load(data_path, allow_pickle=False) as d:
            pixels = np.asarray(d["pixels"], dtype=np.uint8)
            s6 = np.asarray(d["s6"], dtype=np.float32)
            freq_hz = np.asarray(d["freq_hz"], dtype=np.float64)
            plan_sha = str(d["plan_sha256"].item()) if "plan_sha256" in d else "unknown"
        print(f"[Load] 已加载打包数据 {data_path}: N={len(pixels)}, grid={pixels.shape[1:]}, s6={s6.shape}, sha={plan_sha[:12]}")
        return pixels, s6, freq_hz

    if pixels_path is None or sparams_path is None:
        raise FileNotFoundError(f"未找到 {data_path}，且未同时提供 --pixels 与 --sparams")

    plan_sha = hashlib.sha256(pixels_path.read_bytes()).hexdigest()
    if plan_sha.startswith("c1343285"):
        raise RuntimeError(
            "检测到传入了 dataset_stage1/pixels_plan.npy (sha=c1343285...)，"
            "它与 pixels_momentum 的仿真结果不匹配！请改用 pixels_momentum/pixels_plan.npy 或先运行 pack_for_colab.py。"
        )
    pixels_all = np.load(pixels_path, allow_pickle=False).astype(np.uint8)
    with np.load(sparams_path, allow_pickle=False) as d:
        s6_all = np.asarray(d["s6"], dtype=np.float32)
        freq_hz = np.asarray(d["freq_hz"], dtype=np.float64)
        completed = np.asarray(d["completed"], dtype=bool)
    ok = completed & np.isfinite(s6_all).all(axis=(1, 2))
    print(f"[Load] 从原始文件加载有效样本 {int(ok.sum())}/{len(pixels_all)} (plan_sha={plan_sha[:12]})")
    return pixels_all[ok], s6_all[ok], freq_hz


# ===================== 2. 精确无源 2D-CoordResNet + 1D 频域解码器 =====================

def exact_2port_sigma_max(s6: torch.Tensor) -> torch.Tensor:
    """无数值抵消、可微闭式求解互易 2×2 S 矩阵最大奇异值 sigma_max，形状 (B, F)。"""
    r11, i11, r21, i21, r22, i22 = s6.unbind(dim=-1)
    p = (r11**2 + i11**2) + (r21**2 + i21**2)
    r = (r22**2 + i22**2) + (r21**2 + i21**2)
    q_r = (r11 * r21 + i11 * i21) + (r21 * r22 + i21 * i22)
    q_i = (r11 * i21 - i11 * r21) + (r21 * i22 - i21 * r22)
    diff = p - r
    q2 = q_r**2 + q_i**2
    lam_max = 0.5 * (p + r + torch.sqrt(diff * diff + 4.0 * q2 + 1e-12))
    return torch.sqrt(torch.clamp(lam_max, min=1e-12))


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3))
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w)))).unsqueeze(-1).unsqueeze(-1)
        return x * w


class ResSEBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1, dropout: float = 0.05):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.silu(h + self.skip(x))


class SpectralResBlock1D(nn.Module):
    """沿频率轴做多尺度 1D 残差卷积，显式建模连续谐振峰谷与相位旋转。"""

    def __init__(self, ch: int, cond_dim: int, dilation: int = 1, dropout: float = 0.08):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=5, padding=2 * dilation, dilation=dilation, bias=False)
        self.gn1 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, ch)
        # FiLM 条件调制：用 2D 空间潜在特征调制频域滤波响应
        self.film = nn.Linear(cond_dim, ch * 2)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = F.silu(self.gn1(self.conv1(x)))
        h = h * (1.0 + 0.25 * torch.tanh(gamma).unsqueeze(-1)) + 0.25 * beta.unsqueeze(-1)
        h = self.drop(h)
        h = self.gn2(self.conv2(h))
        return F.silu(x + h)


class SpectralAttention1D(nn.Module):
    """沿 80 频点做全局 Multi-Head Self-Attention，捕获跨频带谐振与相位关联。"""

    def __init__(self, ch: int, num_heads: int = 4, dropout: float = 0.08):
        super().__init__()
        self.norm1 = nn.LayerNorm(ch)
        self.attn = nn.MultiheadAttention(ch, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(ch)
        self.ffn = nn.Sequential(
            nn.Linear(ch, ch * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ch * 2, ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F) -> (B, F, C)
        h = x.transpose(1, 2)
        h_n = self.norm1(h)
        attn_out, _ = self.attn(h_n, h_n, h_n, need_weights=False)
        h = h + attn_out
        h = h + self.ffn(self.norm2(h))
        return h.transpose(1, 2)


class CoordResNetSurrogate(nn.Module):
    """
    v3 架构：2D-CoordResNet 空间编码器 + FiLM 调制 1D 频域卷积 + 全局频域自注意力 + 精确 2×2 无源投影层。
    - 数学硬约束: 所有输出严格满足 sigma_max(S) <= 1.0000（零无源违背）。
    """

    def __init__(self, grid_size: int = 8, num_freqs: int = 80, head_hidden: int = 256, head_dropout: float = 0.12, use_spectral_attn: bool = True):
        super().__init__()
        self.grid_size = grid_size
        self.num_freqs = num_freqs
        self.head_hidden = head_hidden
        self.head_dropout = head_dropout
        self.use_spectral_attn = use_spectral_attn

        # 1) 静态空间坐标 + 端口位置掩码
        coords = torch.linspace(-1.0, 1.0, grid_size)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        port_mask = torch.zeros(grid_size, grid_size)
        mid_rows = [grid_size // 2 - 1, grid_size // 2] if grid_size % 2 == 0 else [grid_size // 2]
        for r in mid_rows:
            port_mask[r, 0] = 1.0
            port_mask[r, -1] = -1.0
        static_ch = torch.stack([xx, yy, port_mask], dim=0).unsqueeze(0)
        self.register_buffer("static_ch", static_ch)

        # 2) 多频带傅里叶位置编码 PE(f) -> (1, 32, F)
        t = torch.linspace(0.0, 1.0, num_freqs)
        pe_list = [t, t * 2.0 - 1.0]
        for k in range(1, 16):
            ang = 2.0 * math.pi * k * t
            pe_list.append(torch.sin(ang))
            pe_list.append(torch.cos(ang))
        freq_pe = torch.stack(pe_list, dim=0).unsqueeze(0)
        self.register_buffer("freq_pe", freq_pe)
        pe_dim = freq_pe.shape[1]

        # 3) 2D 空间编码器
        self.stem = nn.Sequential(
            nn.Conv2d(4, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            ResSEBlock(48, 64, dilation=1, dropout=0.04),
            ResSEBlock(64, 96, dilation=2, dropout=0.05),
            ResSEBlock(96, 128, dilation=1, dropout=0.06),
            ResSEBlock(128, 128, dilation=2, dropout=0.06),
            ResSEBlock(128, 128, dilation=1, dropout=0.04),
        )
        self.reduce = nn.Sequential(
            nn.Conv2d(128, 24, kernel_size=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        flat_dim = 24 * grid_size * grid_size
        latent_dim = head_hidden
        self.spatial_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(head_dropout),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
        )

        # 4) 1D 频域解码器 + 全局频域自注意力
        spec_ch = 128
        self.spec_in = nn.Sequential(
            nn.Conv1d(latent_dim + pe_dim, spec_ch, kernel_size=1, bias=False),
            nn.GroupNorm(8, spec_ch),
            nn.SiLU(),
        )
        self.spec_blocks = nn.ModuleList([
            SpectralResBlock1D(spec_ch, latent_dim, dilation=1, dropout=head_dropout * 0.7),
            SpectralResBlock1D(spec_ch, latent_dim, dilation=2, dropout=head_dropout * 0.7),
            SpectralResBlock1D(spec_ch, latent_dim, dilation=4, dropout=head_dropout * 0.5),
            SpectralResBlock1D(spec_ch, latent_dim, dilation=1, dropout=0.0),
        ])
        self.spec_attn = SpectralAttention1D(spec_ch, num_heads=4, dropout=head_dropout * 0.6) if use_spectral_attn else nn.Identity()
        self.spec_out = nn.Conv1d(spec_ch, 6, kernel_size=1)

    def forward(self, mask: torch.Tensor, return_raw: bool = False):
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        b = mask.shape[0]
        x = torch.cat([mask, self.static_ch.expand(b, -1, -1, -1)], dim=1)
        feat = self.reduce(self.blocks(self.stem(x)))
        z = self.spatial_proj(feat)

        z_seq = z.unsqueeze(-1).expand(-1, -1, self.num_freqs)
        h = torch.cat([z_seq, self.freq_pe.expand(b, -1, -1)], dim=1)
        h = self.spec_in(h)
        for idx_b, blk in enumerate(self.spec_blocks):
            h = blk(h, z)
            if idx_b == 2:
                h = self.spec_attn(h)
        s_raw = self.spec_out(h).transpose(1, 2)

        sig_raw = exact_2port_sigma_max(s_raw)
        scale = torch.clamp(sig_raw, min=1.0).unsqueeze(-1)
        s_passive = s_raw / scale

        if return_raw:
            return s_passive, sig_raw
        return s_passive


# ===================== 3. 物理信息混合 Loss 与 TTA 推理 =====================

class PhysicsSParamLoss(nn.Module):
    def __init__(
        self,
        freq_hz: np.ndarray,
        w_mag: float = 0.12,
        w_raw_reg: float = 0.08,
        w_smooth: float = 0.05,
    ):
        super().__init__()
        fw = np.ones(len(freq_hz), dtype=np.float32)
        fw[(freq_hz >= 1.8e9) & (freq_hz <= 4.2e9)] = 2.6   # 基波重点区 (2–4 GHz)
        fw[(freq_hz > 4.2e9) & (freq_hz <= 6.5e9)] = 2.0    # 2 次谐波区 (4–6 GHz)
        fw[freq_hz > 6.5e9] = 1.3                           # 3 次谐波区 (6.5–12 GHz)
        fw = fw / fw.mean()
        self.register_buffer("freq_w", torch.tensor(fw).view(1, -1, 1))
        self.w_mag = w_mag
        self.w_raw_reg = w_raw_reg
        self.w_smooth = w_smooth

    def forward(self, pred: torch.Tensor, sig_raw: torch.Tensor, target: torch.Tensor, sample_w: torch.Tensor) -> torch.Tensor:
        sw = sample_w.view(-1, 1, 1)

        # 1) 频段加权复合实虚部损失（Smooth L1 + L2 矢量精修）
        l_ri = (F.smooth_l1_loss(pred, target, beta=0.04, reduction="none") * self.freq_w * sw).mean()

        # 2) 对数幅值误差（拉高匹配低回损点精度）
        def mag3(s):
            m11 = torch.sqrt(s[..., 0]**2 + s[..., 1]**2 + 1e-8)
            m21 = torch.sqrt(s[..., 2]**2 + s[..., 3]**2 + 1e-8)
            m22 = torch.sqrt(s[..., 4]**2 + s[..., 5]**2 + 1e-8)
            return torch.stack([m11, m21, m22], dim=-1)

        l_mag = (torch.abs(torch.log(mag3(pred) + 0.05) - torch.log(mag3(target) + 0.05)) * self.freq_w * sw).mean()

        # 3) 投影前范数正则：避免 s_raw 无界漂移导致投影梯度饱和
        l_raw = (F.relu(sig_raw - 1.02)**2 * sw.squeeze(-1)).mean()

        # 4) 频域一阶差分一致性（比二阶差分更利于保留尖锐高频谐振峰谷）
        d1_pred = pred[:, 1:, :] - pred[:, :-1, :]
        d1_true = target[:, 1:, :] - target[:, :-1, :]
        l_smooth = (F.l1_loss(d1_pred, d1_true, reduction="none") * sw).mean()

        return l_ri + self.w_mag * l_mag + self.w_raw_reg * l_raw + self.w_smooth * l_smooth


@torch.no_grad()
def predict_single_tta(model: nn.Module, x: torch.Tensor, use_tta: bool = True) -> torch.Tensor:
    if not use_tta:
        return model(x)
    swap = torch.tensor(SWAP_S11_S22_IDX, device=x.device)
    y0 = model(x)
    y1 = model(torch.flip(x, dims=[-2]))
    y2 = model(torch.flip(x, dims=[-1]))[..., swap]
    y3 = model(torch.flip(x, dims=[-2, -1]))[..., swap]
    # 4 个无源矩阵的凸组合在数学上仍严格无源 (sigma_max <= 1)
    return 0.25 * (y0 + y1 + y2 + y3)


@torch.no_grad()
def predict_ensemble(models, x: torch.Tensor, use_tta: bool = True, batch_size: int = 256):
    device = next(models[0].parameters()).device
    preds_per_model = []
    for m in models:
        m.eval()
        chunks = []
        for i in range(0, len(x), batch_size):
            xb = x[i:i + batch_size].to(device)
            chunks.append(predict_single_tta(m, xb, use_tta=use_tta).cpu())
        preds_per_model.append(torch.cat(chunks, dim=0))
    stack = torch.stack(preds_per_model, dim=0)
    return stack.mean(dim=0), stack.std(dim=0, unbiased=False)


# ===================== 4. 训练与评估主流程 =====================

def compute_metrics(pred_np: np.ndarray, true_np: np.ndarray, freq_hz: np.ndarray):
    def to_cplx3(arr):
        return np.stack([
            arr[..., 0] + 1j * arr[..., 1],
            arr[..., 2] + 1j * arr[..., 3],
            arr[..., 4] + 1j * arr[..., 5],
        ], axis=-1)

    p_c = to_cplx3(pred_np)
    t_c = to_cplx3(true_np)
    vec_err = np.abs(p_c - t_c)

    m_2_3 = (freq_hz >= 2.0e9) & (freq_hz <= 3.0e9)
    m_2_4 = (freq_hz >= 2.0e9) & (freq_hz <= 4.0e9)
    m_4_6 = (freq_hz > 4.0e9) & (freq_hz <= 6.0e9)
    m_4_12 = freq_hz > 4.0e9

    sig_max = exact_2port_sigma_max(torch.from_numpy(pred_np)).numpy()
    return {
        "ri_mae_all": float(np.mean(np.abs(pred_np - true_np))),
        "vec_mae_all": float(np.mean(vec_err)),
        "vec_mae_2_3ghz": float(np.mean(vec_err[:, m_2_3, :])),
        "vec_mae_fund_2_4ghz": float(np.mean(vec_err[:, m_2_4, :])),
        "vec_mae_4_6ghz": float(np.mean(vec_err[:, m_4_6, :])),
        "vec_mae_harm_4_12ghz": float(np.mean(vec_err[:, m_4_12, :])),
        "s11_vec_mae_fund": float(np.mean(vec_err[:, m_2_4, 0])),
        "s21_vec_mae_fund": float(np.mean(vec_err[:, m_2_4, 1])),
        "max_sv_pred": float(np.max(sig_max)),
        "passivity_viol_ratio": float(np.mean(sig_max > 1.001)),
    }


def train_one_member(
    member_id: int,
    seed: int,
    x_tr_dev: torch.Tensor,
    y_tr_dev: torch.Tensor,
    w_tr_dev: torch.Tensor,
    x_val_dev: torch.Tensor,
    y_val_np: np.ndarray,
    freq_hz: np.ndarray,
    args,
    device: torch.device,
    init_state_dict=None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CoordResNetSurrogate(
        grid_size=x_val_dev.shape[-1],
        num_freqs=len(freq_hz),
        head_hidden=args.head_hidden,
        head_dropout=args.dropout,
        use_spectral_attn=args.use_spectral_attn,
    ).to(device)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict)

    if getattr(args, "loss_fidelity", False):
        from loss_fidelity_utils import (
            LossFidelitySParamLoss,
            compute_loss_fidelity_metrics,
            predict_single_tta_energy,
        )
        criterion = LossFidelitySParamLoss(freq_hz).to(device)
    else:
        criterion = PhysicsSParamLoss(freq_hz).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    n_tr = len(x_tr_dev)
    bs = args.batch_size
    gen = torch.Generator(device=device).manual_seed(seed)

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for start in range(0, n_tr, bs):
            idx = perm[start:start + bs]
            xb, yb, wb = x_tr_dev[idx], y_tr_dev[idx], w_tr_dev[idx]
            optimizer.zero_grad(set_to_none=True)
            pred, sig_raw = model(xb, return_raw=True)
            loss = criterion(pred, sig_raw, yb, wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(idx)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            if getattr(args, "loss_fidelity", False):
                val_pred = predict_single_tta_energy(model, x_val_dev, use_tta=True).cpu().numpy()
            else:
                val_pred = predict_single_tta(model, x_val_dev, use_tta=True).cpu().numpy()
        val_m = compute_metrics(val_pred, y_val_np, freq_hz)
        if getattr(args, "loss_fidelity", False):
            lf_va = compute_loss_fidelity_metrics(val_pred, y_val_np, freq_hz)
            val_score = (
                0.44 * val_m["vec_mae_fund_2_4ghz"]
                + 0.28 * val_m["vec_mae_4_6ghz"]
                + 0.18 * val_m["vec_mae_all"]
                + 0.60 * (lf_va["gav_mae_2_3ghz"] + lf_va["eta_mae_2_3ghz"])
            )
        else:
            lf_va = None
            val_score = 0.50 * val_m["vec_mae_fund_2_4ghz"] + 0.30 * val_m["vec_mae_4_6ghz"] + 0.20 * val_m["vec_mae_all"]

        if val_score < best_val - 1e-5:
            best_val = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if ep == 1 or ep % 40 == 0 or ep == args.epochs:
            extra = (
                f" | GavBias={lf_va['gav_bias_dB_2_3ghz']:+.3f}dB GavMAE={lf_va['gav_mae_2_3ghz']:.4f}"
                if lf_va is not None else ""
            )
            print(
                f"  [M{member_id} Ep {ep:03d}/{args.epochs}] loss={total_loss/max(1,n_tr):.4f} | "
                f"2-3G={val_m['vec_mae_2_3ghz']:.4f} | 2-4G={val_m['vec_mae_fund_2_4ghz']:.4f} | "
                f"4-6G={val_m['vec_mae_4_6ghz']:.4f} | all={val_m['vec_mae_all']:.4f} | "
                f"max_sv={val_m['max_sv_pred']:.4f}{extra} ({time.time()-t0:.1f}s)",
                flush=True,
            )
        if bad_epochs >= args.patience:
            print(f"  [M{member_id}] Early stop at epoch {ep} (best score={best_val:.4f}, {time.time()-t0:.1f}s)", flush=True)
            break

    model.load_state_dict(best_state)
    return model


def save_eval_plot(pixels_te, pred_te, std_te, true_te, freq_hz, save_path: Path):
    f_ghz = freq_hz / 1e9
    n_show = min(3, len(pixels_te))
    fig, axes = plt.subplots(n_show, 3, figsize=(14, 3.8 * n_show), dpi=140)
    if n_show == 1:
        axes = np.expand_dims(axes, axis=0)

    errs = np.mean(np.abs(pred_te - true_te), axis=(1, 2))
    order = np.argsort(errs)
    picks = [order[0], order[len(order) // 2], order[-1]][:n_show]
    tags = ["Best", "Median", "Worst"]

    theta = np.linspace(0, 2 * np.pi, 200)
    for row, (idx, tag) in enumerate(zip(picks, tags)):
        p, t = pred_te[idx], true_te[idx]
        s11_p, s21_p = p[:, 0] + 1j * p[:, 1], p[:, 2] + 1j * p[:, 3]
        s11_t, s21_t = t[:, 0] + 1j * t[:, 1], t[:, 2] + 1j * t[:, 3]
        unc = float(np.mean(std_te[idx]))

        ax = axes[row, 0]
        ax.plot(f_ghz, 20 * np.log10(np.abs(s11_t) + 1e-6), "k-", lw=1.6, label="|S11| EM")
        ax.plot(f_ghz, 20 * np.log10(np.abs(s11_p) + 1e-6), "r--", lw=1.4, label="|S11| Pred")
        ax.plot(f_ghz, 20 * np.log10(np.abs(s21_t) + 1e-6), "b-", lw=1.6, label="|S21| EM")
        ax.plot(f_ghz, 20 * np.log10(np.abs(s21_p) + 1e-6), "c--", lw=1.4, label="|S21| Pred")
        ax.axvspan(2.0, 4.0, color="#fef3c7", alpha=0.45)
        ax.set_ylim(-35, 1)
        ax.set_ylabel("Mag (dB)")
        ax.set_xlabel("Frequency (GHz)")
        ax.set_title(f"{tag} Test #{idx} | RI-MAE={errs[idx]:.4f} | Std={unc:.4f}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, ncol=2)

        ax = axes[row, 1]
        ax.plot(np.cos(theta), np.sin(theta), "k-", lw=0.8, alpha=0.5)
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        ax.plot(s11_t.real, s11_t.imag, "k-", lw=1.3, alpha=0.45, label="EM 0.5-12G")
        ax.plot(s11_p.real, s11_p.imag, "r--", lw=1.1, alpha=0.55, label="Pred 0.5-12G")
        fm = (f_ghz >= 2.0) & (f_ghz <= 4.0)
        ax.plot(s11_t[fm].real, s11_t[fm].imag, "bo-", ms=3, lw=1.8, label="EM 2-4G")
        ax.plot(s11_p[fm].real, s11_p[fm].imag, "r^-", ms=3, lw=1.4, label="Pred 2-4G")
        ax.set_aspect("equal")
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_title("S11 Polar / Smith Plane")
        ax.legend(fontsize=7, loc="lower left")

        draw_pixel_layout(
            axes[row, 2],
            pixels_te[idx],
            title=f"8x8 Copper Layout (Fill={pixels_te[idx].mean()*100:.1f}%)",
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[Plot] 测试集评估图已保存 -> {save_path}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("colab_dataset.npz"))
    parser.add_argument("--pixels", type=Path, default=None)
    parser.add_argument("--sparams", type=Path, default=None)
    parser.add_argument("--al-data", type=Path, nargs="*", default=[])
    parser.add_argument("--al-weight", type=float, default=3.0)
    parser.add_argument("--al-weights", type=float, nargs="*", default=[])
    parser.add_argument("--loss-fidelity", action="store_true", help="启用物理损耗保真 + 偏置级联器件端阻抗监督 + 保能量 TTA/集成")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("surrogate_ensemble.pt"))
    parser.add_argument("--ensemble", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-3)
    parser.add_argument("--head-hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument("--patience", type=int, default=65)
    parser.add_argument("--no-spectral-attn", dest="use_spectral_attn", action="store_false")
    parser.set_defaults(use_spectral_attn=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    arch_ver = 3 if args.use_spectral_attn else 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[Device] {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
        + f" | Arch=v{arch_ver} (SpectralAttn={args.use_spectral_attn})",
        flush=True,
    )

    pixels, s6, freq_hz = load_dataset(args.data, args.pixels, args.sparams)
    tr_idx, va_idx, te_idx = stratified_d2_split(pixels, seed=args.seed, val_ratio=0.1, test_ratio=0.1)
    heldout_hashes = {canonical_d2_key(m) for m in pixels[va_idx]} | {canonical_d2_key(m) for m in pixels[te_idx]}
    here_dir = Path(__file__).resolve().parent
    for bdir in (
        here_dir / "random_pa_bridge_demo",
        here_dir / "random_pa_v5_benchmark" / "seed_294959",
        here_dir / "random_pa_v5_benchmark" / "seed_351396",
        here_dir / "pa60_pulled_match",
    ):
        for fn in ("best_imn_mask.npy", "best_omn_mask.npy"):
            if (bdir / fn).exists():
                heldout_hashes.add(canonical_d2_key(np.load(bdir / fn).astype(np.uint8)))

    p_tr, s_tr = pixels[tr_idx], s6[tr_idx]
    w_tr = np.ones(len(p_tr), dtype=np.float32)
    seen_tr = {canonical_d2_key(m) for m in p_tr}

    for i_al, al_path in enumerate(args.al_data):
        if not al_path.exists():
            continue
        ap, as6, af = load_dataset(al_path)
        assert np.allclose(af, freq_hz, rtol=0, atol=1000.0), f"{al_path} 频点与主数据集不一致"
        w_val = args.al_weights[i_al] if i_al < len(args.al_weights) else args.al_weight
        keep_idx = []
        for j, m in enumerate(ap):
            k = canonical_d2_key(m)
            if k in heldout_hashes or k in seen_tr:
                continue
            seen_tr.add(k)
            keep_idx.append(j)
        n_skip = len(ap) - len(keep_idx)
        if keep_idx:
            ap, as6 = ap[keep_idx], as6[keep_idx]
            p_tr = np.concatenate([p_tr, ap], axis=0)
            s_tr = np.concatenate([s_tr, as6], axis=0)
            w_tr = np.concatenate([w_tr, np.full(len(ap), w_val, dtype=np.float32)], axis=0)
        print(f"[AL] 已并入主动学习样本 {al_path.name}: +{len(keep_idx)} 组 (weight={w_val}, 防泄露/去重剔除={n_skip})", flush=True)

    p_tr_aug, s_tr_aug, w_tr_aug = augment_d2_4x(p_tr, s_tr, w_tr)
    print(
        f"[Split] Raw Train={len(tr_idx)} (+AL={len(p_tr)-len(tr_idx)}) -> 4x Aug Train={len(p_tr_aug)} | "
        f"Val={len(va_idx)} | Test={len(te_idx)}",
        flush=True,
    )

    x_tr_dev = torch.from_numpy(p_tr_aug.astype(np.float32)).to(device)
    y_tr_dev = torch.from_numpy(s_tr_aug.astype(np.float32)).to(device)
    w_tr_dev = torch.from_numpy(w_tr_aug.astype(np.float32)).to(device)
    x_val_dev = torch.from_numpy(pixels[va_idx].astype(np.float32)).to(device)
    y_val_np = s6[va_idx].astype(np.float32)
    x_te = torch.from_numpy(pixels[te_idx].astype(np.float32))
    y_te = torch.from_numpy(s6[te_idx].astype(np.float32))

    resume_states = None
    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        if ckpt.get("arch_version") == arch_ver:
            resume_states = ckpt["models_state_dict"]
            args.ensemble = len(resume_states)
            print(f"[Resume] 加载已有 v{arch_ver} 集成权重 {args.resume} ({args.ensemble} members)", flush=True)
        else:
            print(f"[Resume] 检测到旧版 v{ckpt.get('arch_version', 1)} 权重，已自动从头训练 v{arch_ver} 架构", flush=True)

    models = []
    for m_id in range(args.ensemble):
        seed_m = args.seed + m_id * 101
        init_sd = resume_states[m_id] if resume_states is not None else None
        model = train_one_member(
            m_id, seed_m, x_tr_dev, y_tr_dev, w_tr_dev, x_val_dev, y_val_np, freq_hz, args, device, init_state_dict=init_sd
        )
        models.append(model)

    if args.loss_fidelity:
        from loss_fidelity_utils import compute_loss_fidelity_metrics, predict_ensemble_energy
        pred_te_t, std_te_t, _ = predict_ensemble_energy(models, x_te, use_tta=True)
    else:
        pred_te_t, std_te_t = predict_ensemble(models, x_te, use_tta=True)
    pred_te, std_te = pred_te_t.numpy(), std_te_t.numpy()
    metrics = compute_metrics(pred_te, y_te.numpy(), freq_hz)
    if args.loss_fidelity:
        metrics["loss_fidelity_2_3ghz"] = compute_loss_fidelity_metrics(pred_te, y_te.numpy(), freq_hz)

    true_err_per_sample = np.mean(np.abs(pred_te - y_te.numpy()), axis=(1, 2))
    pred_std_per_sample = np.mean(std_te, axis=(1, 2))
    if len(true_err_per_sample) >= 3 and np.std(pred_std_per_sample) > 1e-8:
        unc_corr = float(np.corrcoef(true_err_per_sample, pred_std_per_sample)[0, 1])
    else:
        unc_corr = 0.0
    metrics["uncertainty_error_corr"] = unc_corr

    print(f"\n================ 测试集集成验收报告 (v{arch_ver} Exact-Passive + 4x TTA, loss_fidelity={args.loss_fidelity}) ================")
    for k, v in metrics.items():
        if isinstance(v, dict):
            print(f"  {k:24s}: {json.dumps(v)}")
        else:
            print(f"  {k:24s}: {v:.5f}")
    print("================================================================================", flush=True)

    payload = {
        "arch_version": arch_ver,
        "use_spectral_attn": bool(args.use_spectral_attn),
        "loss_fidelity": bool(args.loss_fidelity),
        "model_class": "CoordResNetSurrogate",
        "grid_size": int(pixels.shape[-1]),
        "num_freqs": int(len(freq_hz)),
        "head_hidden": int(args.head_hidden),
        "head_dropout": float(args.dropout),
        "freq_hz": freq_hz.tolist(),
        "channels": ["ReS11", "ImS11", "ReS21", "ImS21", "ReS22", "ImS22"],
        "models_state_dict": [{k: v.cpu() for k, v in m.state_dict().items()} for m in models],
        "test_metrics": metrics,
        "train_raw_count": int(len(p_tr)),
        "train_aug_count": int(len(p_tr_aug)),
        "seen_canonical_hashes": sorted(set(canonical_d2_key(m).hex() for m in p_tr)),
    }
    torch.save(payload, args.out)
    print(f"[Save] 集成代理模型已保存 -> {args.out} ({args.out.stat().st_size / (1024*1024):.2f} MB)")

    (args.out.with_suffix(".metrics.json")).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    plot_name = "test_eval_report.png" if args.out.stem == "surrogate_ensemble" else f"{args.out.stem}_eval.png"
    save_eval_plot(pixels[te_idx], pred_te, std_te, y_te.numpy(), freq_hz, args.out.with_name(plot_name))


if __name__ == "__main__":
    main()
