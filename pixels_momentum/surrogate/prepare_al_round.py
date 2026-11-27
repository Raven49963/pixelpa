# -*- coding: utf-8 -*-
r"""
主动学习（Active Learning）回流本地 ADS 全自动准备工具（支持 100% 无界面直出 Momentum 输入！）。

功能：
  1. 合并 Colab/本地 GA 导出的 Top-K 签核候选（--top-npy，优先排在最前）与主动学习批次（--in-npy）
  2. 可选混入 dataset_stage1/pixels_plan.npy 中的极稀疏/极稠密高多样性样本补盲
  3. 严格通过 generate_pixels.validate_mask 检验并按 D2 对称去重
  4. 当启用 --headless-prepare 时，直接复用已验证的 Momentum 模板（proj.cfg/ltd/pin/prt/opt）并生成
     精确 EGS Archive 几何文件 proj_a（已对带空洞真值 px_0004 验证：VEC_MAE=0.000098），
     完全免去手动打开 ADS GUI Python Console，可直接交给 batch_momentum.py solve 极速跑 AFS！

用法：
  & "ads-python" prepare_al_round.py `
    --top-npy "ga_outputs\ga_top_candidates.npy" `
    --in-npy "ga_outputs\ga_al_batch.npy" --round 1 --headless-prepare
"""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PIXELS_ROOT = HERE.parent
sys.path.insert(0, str(PIXELS_ROOT))
from generate_pixels import validate_mask
import batch_momentum as bm


DEFAULT_TEMPLATE_RUN = Path(os.environ.get("RF_ADS_MOMENTUM_TEMPLATE_RUN",
    PIXELS_ROOT.parent.parent / "work" / "pixels_momentum" / "runs" / "px_0005")).resolve()
DEFAULT_TEMPLATE_XML = Path(os.environ.get("RF_ADS_MOMENTUM_TEMPLATE_XML",
    PIXELS_ROOT / "CG2H40010F_Pixels_wrk" / "CG2H40010F_Momentum_lib"
    / "pixel_cell" / "em%Setup" / "emStateFile.xml")).resolve()


def canonical_d2(mask: np.ndarray) -> bytes:
    return min(
        mask.tobytes(),
        mask[::-1, :].tobytes(),
        mask[:, ::-1].tobytes(),
        mask[::-1, ::-1].tobytes(),
    )


def mask_to_egs_proj_a(mask: np.ndarray) -> str:
    """将 8x8 掩码导出为与 ADS Momentum gppMergeAllShapes 完全一致的 EGS Archive 几何。"""
    rects = [
        (c * bm.PITCH, r * bm.PITCH, c * bm.PITCH + bm.PIXEL, r * bm.PITCH + bm.PIXEL)
        for r, c in zip(*np.nonzero(mask))
    ]
    lo, hi = bm.MID - bm.FEED_WIDTH / 2.0, bm.MID + bm.FEED_WIDTH / 2.0
    rects.extend([(bm.PORT_X[0], lo, bm.OVERLAP, hi), (bm.SPAN - bm.OVERLAP, lo, bm.PORT_X[1], hi)])
    lines = ["UNITS MM,10000;", "EDIT proj;"]
    for x1, y1, x2, y2 in rects:
        lines.append(f"ADD P1 :W0.000000  {x1:.4f},{y1:.4f} {x2:.4f},{y1:.4f} {x2:.4f},{y2:.4f} {x1:.4f},{y2:.4f};")
    lines.append("SAVE;")
    return "\n".join(lines) + "\n"


def headless_prepare_runs(masks: np.ndarray, runs_dir: Path, template_run: Path, template_xml: Path):
    """无需 ADS GUI，直接为每组掩码生成 batch_momentum.py solve 可直接消费的 Momentum 目录。"""
    template_bytes = template_xml.read_bytes()
    runs_dir.mkdir(parents=True, exist_ok=True)
    for i, mask in enumerate(masks):
        validate_mask(mask)
        name = bm.cell_name(i)
        run = runs_dir / name
        run.mkdir(exist_ok=True)
        for fn in ("proj.cfg", "proj.ltd", "proj.pin", "proj.prt", "proj.opt", "proj.sti"):
            shutil.copy2(template_run / fn, run / fn)
        (run / "proj_a").write_text(mask_to_egs_proj_a(mask), encoding="utf-8")
        bm.validate_em_inputs(run)
        key = bm.input_key(mask, template_bytes)
        bm.write_json(
            run / "prepared.json",
            {
                "key": key,
                "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
                "index": i,
                "recipe_version": bm.RECIPE_VERSION,
                "prepared_mode": "headless_egs",
            },
        )
    print(f"[HeadlessPrep] 已无界面生成 {len(masks)} 组 Momentum 输入 -> {runs_dir}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--top-npy", type=Path, default=None, help="优先纳入的 Top-K 签核候选 (如 ga_top_candidates.npy)")
    parser.add_argument("--in-npy", type=Path, required=True, help="主动学习候选 (如 ga_al_batch.npy)")
    parser.add_argument("--round", type=int, default=1, help="主动学习轮次编号（1, 2, 3...）")
    parser.add_argument("--base-plan", type=Path, default=PIXELS_ROOT / "pixels_plan.npy", help="已有主数据集（用于去重）")
    parser.add_argument("--extra-diverse-plan", type=Path, default=None, help="可选：dataset_stage1/pixels_plan.npy")
    parser.add_argument("--extra-count", type=int, default=0, help="可选：从 extra-diverse-plan 抽极稀疏/极稠密样本数")
    parser.add_argument("--headless-prepare", action="store_true", help="直接无界面生成 Momentum 输入，免开 ADS GUI")
    parser.add_argument("--template-run", type=Path, default=DEFAULT_TEMPLATE_RUN)
    parser.add_argument("--template-xml", type=Path, default=DEFAULT_TEMPLATE_XML)
    args = parser.parse_args()

    seen_base = set()
    if args.base_plan.exists():
        base = np.load(args.base_plan, allow_pickle=False)
        for m in base:
            seen_base.add(canonical_d2(m))

    selected = []
    seen_round = set()
    skipped_dup = 0
    skipped_bad = 0
    n_from_top = 0

    # 1) 优先纳入全部 Top-K 签核候选（即使和主库重合也纳入本轮统一签核，仅在轮内去重）
    if args.top_npy and args.top_npy.exists():
        top_arr = np.load(args.top_npy, allow_pickle=False).astype(np.uint8)
        for m in top_arr:
            try:
                validate_mask(m)
            except Exception:
                skipped_bad += 1
                continue
            k = canonical_d2(m)
            if k in seen_round:
                continue
            seen_round.add(k)
            selected.append(m)
            n_from_top += 1

    # 2) 追加主动学习批次（对主库 + 轮内严格去重）
    cand = np.load(args.in_npy, allow_pickle=False).astype(np.uint8)
    for m in cand:
        try:
            validate_mask(m)
        except Exception:
            skipped_bad += 1
            continue
        k = canonical_d2(m)
        if k in seen_round or k in seen_base:
            skipped_dup += 1
            continue
        seen_round.add(k)
        selected.append(m)

    # 3) 可选极端密度补盲
    added_extra = 0
    if args.extra_diverse_plan and args.extra_diverse_plan.exists() and args.extra_count > 0:
        ext = np.load(args.extra_diverse_plan, allow_pickle=False).astype(np.uint8)
        fills = ext.mean(axis=(1, 2))
        order = np.argsort(fills)
        half = args.extra_count // 2
        pick_pool = list(order[: half * 3]) + list(order[::-1][: (args.extra_count - half) * 3])
        for idx in pick_pool:
            if added_extra >= args.extra_count:
                break
            m = ext[idx]
            try:
                validate_mask(m)
            except Exception:
                continue
            k = canonical_d2(m)
            if k in seen_round or k in seen_base:
                continue
            seen_round.add(k)
            selected.append(m)
            added_extra += 1

    if not selected:
        raise RuntimeError("去重与校验后无可用新样本！")

    out_arr = np.stack(selected, axis=0).astype(np.uint8)
    round_dir = PIXELS_ROOT / f"al_round{args.round}"
    round_dir.mkdir(parents=True, exist_ok=True)
    out_plan = round_dir / "pixels_plan.npy"
    np.save(out_plan, out_arr, allow_pickle=False)

    runs_dir = round_dir / "runs"
    res_dir = round_dir / "results"

    print(f"[AL Round {args.round}] 已生成 {len(out_arr)} 组候选 -> {out_plan}")
    print(
        f"  构成: Top-K签核={n_from_top}, 其余AL候选={len(out_arr)-n_from_top-added_extra}, "
        f"极端密度补盲={added_extra} | 跳过重复={skipped_dup}, 非法={skipped_bad}"
    )

    if args.headless_prepare:
        headless_prepare_runs(out_arr, runs_dir, args.template_run, args.template_xml)
        print("\n已无界面准备完成，可直接执行 Momentum AFS 求解：")
        print(
            f'  & "ads-python" '
            f'"{PIXELS_ROOT / "batch_momentum.py"}" solve --plan "{out_plan}" --runs "{runs_dir}" '
            f'--results "{res_dir}" --jobs 3 --threads 4 --sweep-mode afs'
        )


if __name__ == "__main__":
    main()
