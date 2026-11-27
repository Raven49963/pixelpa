# -*- coding: utf-8 -*-
r"""
本地打包与防错配校验脚本（使用 ADS 自带 Python 运行，无需 PyTorch）。

功能：
  1. 直接读取 pixels_momentum/pixels_plan.npy 与 results/samples/px_*.npz
     （支持在 Momentum 跑完部分样本如 200/600 或全部 600/600 时随时打包）
  2. 逐样本核对 mask_sha256，从根源杜绝拿错 dataset_stage1/pixels_plan.npy 导致的 X/Y 错配
  3. 检查每个样本的无源性 max_sv（2x2 S 矩阵最大奇异值）和互易性误差，自动过滤异常样本
  4. 生成单文件 colab_dataset.npz + 拷贝 target_zopt.csv + 打包成 colab_upload.zip，一键上传 Google Colab

用法：
  & "ads-python" pack_for_colab.py
"""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parent
PIXELS_ROOT = HERE.parent
DEFAULT_PLAN = PIXELS_ROOT / "pixels_plan.npy"
DEFAULT_SAMPLES_DIR = PIXELS_ROOT / "results" / "samples"
DEFAULT_TARGET_CSV = PIXELS_ROOT.parent / "target_zopt.csv"
DEFAULT_OUT_DIR = HERE / "colab_bundle"

EXPECTED_PLAN_SHA256_PREFIX = "7a131a85"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def compute_max_sv(s6: np.ndarray) -> float:
    """无数值抵消的 2x2 互易 S 矩阵最大奇异值闭式解（基于 Hermitian 矩阵 S^H S 特征值）。"""
    s11 = s6[:, 0].astype(np.float64) + 1j * s6[:, 1].astype(np.float64)
    s21 = s6[:, 2].astype(np.float64) + 1j * s6[:, 3].astype(np.float64)
    s22 = s6[:, 4].astype(np.float64) + 1j * s6[:, 5].astype(np.float64)
    p = (s11.real**2 + s11.imag**2) + (s21.real**2 + s21.imag**2)
    r = (s22.real**2 + s22.imag**2) + (s21.real**2 + s21.imag**2)
    q = np.conj(s11) * s21 + np.conj(s21) * s22
    diff = p - r
    q2 = q.real**2 + q.imag**2
    lam_max = 0.5 * (p + r + np.sqrt(diff * diff + 4.0 * q2))
    return float(np.max(np.sqrt(np.maximum(lam_max, 0.0))))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN, help="pixels_plan.npy 路径")
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR, help="results/samples 目录")
    parser.add_argument("--target-csv", type=Path, default=DEFAULT_TARGET_CSV, help="target_zopt.csv 路径")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="打包输出目录")
    parser.add_argument("--max-sv-limit", type=float, default=1.03, help="无源性最大奇异值过滤阈值")
    parser.add_argument("--max-recip-limit", type=float, default=1e-2, help="互易性残差过滤阈值")
    parser.add_argument("--dataset-name", type=str, default="colab_dataset.npz", help="输出数据集文件名")
    parser.add_argument("--no-zip", action="store_true", help="不生成 colab_upload.zip")
    args = parser.parse_args()

    plan_path = args.plan.resolve()
    samples_dir = args.samples_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    plan_sha = sha256_bytes(plan_path.read_bytes())
    masks = np.load(plan_path, allow_pickle=False)
    print(f"[Plan] {plan_path}")
    print(f"       shape={masks.shape}, dtype={masks.dtype}, sha256={plan_sha[:16]}")
    if plan_path == DEFAULT_PLAN.resolve() and not plan_sha.startswith(EXPECTED_PLAN_SHA256_PREFIX):
        print(f"[WARN] pixels_plan.npy SHA256 与预期 ({EXPECTED_PLAN_SHA256_PREFIX}...) 不一致，请确认未覆盖！")

    valid_ids = []
    valid_masks = []
    valid_s6 = []
    valid_sv = []
    valid_recip = []
    freq_hz = None
    channels = None

    mismatch_ids = []
    bad_qa_ids = []
    corrupt_ids = []

    for idx in range(len(masks)):
        sample_file = samples_dir / f"px_{idx:04d}.npz"
        if not sample_file.exists():
            continue
        try:
            with np.load(sample_file, allow_pickle=False) as d:
                s6 = np.asarray(d["s6"], dtype=np.float32)
                f_hz = np.asarray(d["freq_hz"], dtype=np.float64)
                file_mask_sha = str(d["mask_sha256"].item()) if "mask_sha256" in d else ""
                recip = float(d["reciprocity_error"].item()) if "reciprocity_error" in d else 0.0
                ch = d["channels"] if "channels" in d else np.array(["ReS11", "ImS11", "ReS21", "ImS21", "ReS22", "ImS22"])
        except Exception as e:
            corrupt_ids.append((idx, str(e)))
            continue

        expected_mask_sha = sha256_bytes(np.asarray(masks[idx], dtype=np.uint8).tobytes())
        if file_mask_sha and file_mask_sha != expected_mask_sha:
            mismatch_ids.append(idx)
            continue

        if not np.isfinite(s6).all():
            bad_qa_ids.append((idx, "non-finite"))
            continue

        if freq_hz is None:
            freq_hz = f_hz
            channels = ch
        elif not np.allclose(freq_hz, f_hz, rtol=0, atol=1000.0):
            bad_qa_ids.append((idx, "freq-grid-mismatch"))
            continue

        max_sv = compute_max_sv(s6)
        if max_sv > args.max_sv_limit or recip > args.max_recip_limit:
            bad_qa_ids.append((idx, f"max_sv={max_sv:.4f}, recip={recip:.2e}"))
            continue

        valid_ids.append(idx)
        valid_masks.append(masks[idx])
        valid_s6.append(s6)
        valid_sv.append(max_sv)
        valid_recip.append(recip)

    if mismatch_ids:
        raise RuntimeError(
            f"[FATAL] 发现 {len(mismatch_ids)} 组样本 mask_sha256 与 {plan_path} 不匹配（例如 px_{mismatch_ids[0]:04d}）！\n"
            f"请检查是否误选了 dataset_stage1/pixels_plan.npy！"
        )

    if not valid_ids:
        raise RuntimeError(f"在 {samples_dir} 中未找到任何有效的已求解样本 (.npz)")

    pixels_arr = np.stack(valid_masks, axis=0).astype(np.uint8)
    s6_arr = np.stack(valid_s6, axis=0).astype(np.float32)
    ids_arr = np.asarray(valid_ids, dtype=np.int32)
    sv_arr = np.asarray(valid_sv, dtype=np.float32)
    recip_arr = np.asarray(valid_recip, dtype=np.float32)

    out_npz = out_dir / args.dataset_name
    np.savez_compressed(
        out_npz,
        pixels=pixels_arr,
        s6=s6_arr,
        freq_hz=freq_hz,
        sample_ids=ids_arr,
        max_sv=sv_arr,
        reciprocity_error=recip_arr,
        channels=channels,
        plan_sha256=np.array(plan_sha),
    )

    summary = {
        "total_plan": int(len(masks)),
        "valid_packed": int(len(valid_ids)),
        "bad_qa_count": len(bad_qa_ids),
        "corrupt_count": len(corrupt_ids),
        "plan_sha256": plan_sha,
        "pixels_shape": list(pixels_arr.shape),
        "s6_shape": list(s6_arr.shape),
        "freq_ghz_range": [float(freq_hz[0] / 1e9), float(freq_hz[-1] / 1e9)],
        "max_sv_max": float(sv_arr.max()),
        "max_sv_p95": float(np.percentile(sv_arr, 95)),
        "max_recip": float(recip_arr.max()),
        "bad_qa_examples": bad_qa_ids[:10],
    }
    (out_dir / "pack_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # 拷贝 target_zopt.csv 与 Colab 脚本进 bundle 目录，方便直接打包上传
    files_to_zip = [out_npz, out_dir / "pack_summary.json"]
    if args.target_csv.exists():
        dst_csv = out_dir / "target_zopt.csv"
        shutil.copy2(args.target_csv, dst_csv)
        files_to_zip.append(dst_csv)
    for script_name in ("train_surrogate.py", "optimize_ga.py"):
        sp = HERE / script_name
        if sp.exists():
            dst_sp = out_dir / script_name
            shutil.copy2(sp, dst_sp)
            files_to_zip.append(dst_sp)

    if not args.no_zip:
        zip_path = out_dir / "colab_upload.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fp in files_to_zip:
                zf.write(fp, arcname=fp.name)
        print(f"[Zip]  已生成一键上传包 -> {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")

    print(
        f"[Done] 有效打包 {len(valid_ids)}/{len(masks)} 组 | "
        f"max_sv(max)={sv_arr.max():.5f}, max_recip={recip_arr.max():.2e} | "
        f"QA剔除={len(bad_qa_ids)}, 损坏={len(corrupt_ids)}"
    )
    print(f"       输出数据 -> {out_npz}")


if __name__ == "__main__":
    main()
