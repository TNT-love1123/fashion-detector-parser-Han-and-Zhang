# -*- coding: utf-8 -*-
"""时尚图像服装检测与解析演示系统 —— 主程序入口。

功能:
    输入一张（或整个目录的）时尚图片，依次完成:
      0. 数据清洗：解码校验、三通道 RGB 统一、MD5 去重、统计报告、长边缩放；
      1. Faster R-CNN 目标检测（人物 / 背包 / 手提包 / 领带等服装相关目标）;
      2. DeepLabV3 语义分割（服装解析，逐像素分类）;
      3. 检测框与分割掩码叠加可视化，保存结果图片。

用法示例:
    # 处理 examples 目录下全部图片，结果写入 results/
    python main.py --input examples --output results

    # 处理单张图片
    python main.py --input examples/fashion1.jpg --output results

    # 调整检测置信度阈值
    python main.py --input examples --output results --score-thresh 0.6
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import (  # noqa: E402
    FashionDetector,
    FashionSegmenter,
    ImageCleaner,
    build_composite,
    build_overview_grid,
    draw_detections,
    overlay_masks,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="基于预训练模型的时尚图像服装检测与解析演示系统"
    )
    parser.add_argument(
        "--input", type=str, default="examples",
        help="输入图片路径或包含图片的目录（默认: examples）",
    )
    parser.add_argument(
        "--output", type=str, default="results",
        help="结果图片保存目录（默认: results）",
    )
    parser.add_argument(
        "--score-thresh", type=float, default=0.5,
        help="检测置信度阈值，低于该值的框被丢弃（默认: 0.5）",
    )
    parser.add_argument(
        "--image-size", type=int, default=520,
        help="分割模型输入缩放尺寸（默认: 520）",
    )
    parser.add_argument(
        "--max-side", type=int, default=640,
        help="清洗后图片长边上限（默认: 640）",
    )
    return parser.parse_args()


def collect_images(input_path: Path) -> list[Path]:
    """收集输入路径下的所有图片文件。"""
    if input_path.is_file():
        return [input_path]
    images = sorted(
        p for p in input_path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES
    )
    return images


def process_one(
    stem: str,
    image_rgb: np.ndarray,
    detector: FashionDetector,
    segmenter: FashionSegmenter,
    output_dir: Path,
) -> dict:
    """处理单张图片，保存三联对比图与最终叠加结果图。"""
    # 1. 目标检测
    detections = detector.detect(image_rgb)

    # 2. 服装解析（语义分割）
    pred_mask = segmenter.segment(Image.fromarray(image_rgb))

    # 3. 可视化
    detection_img = draw_detections(image_rgb, detections)
    segmentation_img = overlay_masks(image_rgb, pred_mask)
    # 最终结果: 检测框 + 分割掩码同时叠加
    final_img = overlay_masks(detection_img, pred_mask)

    composite = build_composite(image_rgb, detection_img, segmentation_img)

    composite_path = output_dir / f"{stem}_composite.jpg"
    final_path = output_dir / f"{stem}_result.jpg"

    # 保存时转回 BGR 供 OpenCV 写入
    cv2.imwrite(str(composite_path), cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(final_path), cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR))

    labels = [f"{d['label']}({d['score']:.2f})" for d in detections]
    return {
        "name": f"{stem}.jpg",
        "num_detections": len(detections),
        "labels": labels,
        "composite_path": composite_path,
        "final_path": final_path,
        "composite": composite,
    }


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"输入路径不存在: {input_path}")

    images = collect_images(input_path)
    if not images:
        raise RuntimeError(f"在 {input_path} 中未找到图片文件")

    # 0. 数据清洗：解码校验、三通道统一、MD5 去重、统计报告、长边缩放
    cleaner = ImageCleaner(max_long_side=args.max_side)
    records = cleaner.clean(images)
    report_path = output_dir / "cleaning_report.csv"
    cleaner.save_report(records, report_path)
    kept, rejected = cleaner.summarize(records)
    print(f"[数据清洗] 共 {len(records)} 张，保留 {kept} 张，剔除 {rejected} 张")
    for r in records:
        if not r["kept"]:
            print(f"    剔除: {r['name']} —— {r['reason']}")
    print(f"[数据清洗] 清洗报告: {report_path.resolve()}")

    import torch  # noqa: PLC0415
    device_name = "CUDA" if torch.cuda.is_available() else "CPU"
    print(f"[初始化] 设备: {device_name}")
    detector = FashionDetector(
        score_threshold=args.score_thresh,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    segmenter = FashionSegmenter(
        image_size=args.image_size,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    results: list[dict] = []
    kept_records = [r for r in records if r["kept"]]
    for idx, record in enumerate(kept_records, start=1):
        stem = Path(record["name"]).stem
        print(f"[处理 {idx}/{len(kept_records)}] {record['name']}")
        info = process_one(stem, record["image_rgb"], detector, segmenter, output_dir)
        results.append(info)
        print(f"    检测到 {info['num_detections']} 个目标: "
              f"{', '.join(info['labels']) if info['labels'] else '无'}")

    # 汇总总览图
    overview = build_overview_grid(
        [r["composite"] for r in results],
        [r["name"] for r in results],
        cols=3,
    )
    overview_path = output_dir / "overview.jpg"
    cv2.imwrite(str(overview_path), cv2.cvtColor(overview, cv2.COLOR_RGB2BGR))

    print("\n[完成] 结果保存目录:", output_dir.resolve())
    print("       清洗报告:   cleaning_report.csv")
    print("       三联对比图: *_composite.jpg")
    print("       最终叠加图: *_result.jpg")
    print("       总览拼图:   overview.jpg")


if __name__ == "__main__":
    main()
