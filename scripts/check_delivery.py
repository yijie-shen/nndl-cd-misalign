#!/usr/bin/env python3
"""交付自检：检查某个 TAG 的推理结果是否齐全、内部一致。只读，不修改任何文件。

用法：
  python check_delivery.py $RESULTS --tag base_seed0
  python check_delivery.py $RESULTS --tag reg_ecc_bit_seed0 --protocols P2 --no-clean --any-valid
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

CONDITIONS = ["clean", "T1", "T2", "T4", "T8", "T16", "R0.5", "R1", "R2",
              "S1.01", "S1.02", "L2", "L4", "L8"]
SHARED_VALID_PIXELS = 129_578_755
TILES = 2048


def check_group(path, any_valid):
    problems = []
    metrics_path = path / "metrics.json"
    cm_path = path / "cm_per_image.npz"
    pred_dir = path / "pred"
    if not metrics_path.is_file():
        return None, ["缺 metrics.json"]
    metrics = json.loads(metrics_path.read_text())
    for key in ("checkpoint_sha256", "net", "valid_pixels", "confusion_matrix", "metrics"):
        if key not in metrics:
            problems.append(f"metrics.json 缺字段 {key}")
    n_pred = len(list(pred_dir.glob("*.png"))) if pred_dir.is_dir() else 0
    if n_pred != TILES:
        problems.append(f"预测 PNG {n_pred} 张，应为 {TILES}")
    if not cm_path.is_file():
        problems.append("缺 cm_per_image.npz")
    else:
        with np.load(cm_path) as data:
            cm = data["cm"]
        if cm.shape != (TILES, 2, 2):
            problems.append(f"逐块混淆矩阵形状 {cm.shape}，应为 ({TILES}, 2, 2)")
        elif "confusion_matrix" in metrics and cm.sum(axis=0).tolist() != metrics["confusion_matrix"]:
            problems.append("逐块混淆矩阵之和与 metrics.json 不一致")
    if not any_valid and metrics.get("valid_pixels") != SHARED_VALID_PIXELS:
        problems.append(f"有效像素 {metrics.get('valid_pixels')}，应为 {SHARED_VALID_PIXELS}")
    f1 = metrics.get("metrics", {}).get("f1")
    return (None if f1 is None else f1 * 100), problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--protocols", nargs="+", default=["P1", "P2", "P3"])
    parser.add_argument("--no-clean", action="store_true", help="F4 配准组没有 clean")
    parser.add_argument("--any-valid", action="store_true", help="F4 配准组的有效区小于共用有效区")
    args = parser.parse_args()
    conditions = [c for c in CONDITIONS if not (args.no_clean and c == "clean")]
    failed = 0
    shas = set()
    print(f"{'组':<34} {'F1(%)':>8}  状态")
    for protocol in args.protocols:
        for condition in conditions:
            name = f"v3p_{args.tag}_{protocol}_{condition}"
            path = args.results / name
            if not path.is_dir():
                print(f"{name:<34} {'-':>8}  缺目录")
                failed += 1
                continue
            f1, problems = check_group(path, args.any_valid)
            sha = json.loads((path / "metrics.json").read_text()).get("checkpoint_sha256") if (path / "metrics.json").is_file() else None
            if sha:
                shas.add(sha)
            status = "OK" if not problems else "；".join(problems)
            failed += bool(problems)
            print(f"{name:<34} {('%.3f' % f1) if f1 is not None else '-':>8}  {status}")
    if len(shas) > 1:
        print(f"警告：同一 TAG 出现了 {len(shas)} 个不同的权重 SHA256")
        failed += 1
    total = len(args.protocols) * len(conditions)
    print(f"\n{args.tag}：{total - failed}/{total} 组通过" + ("" if not failed else "，有问题，请勿当作完成交付"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
