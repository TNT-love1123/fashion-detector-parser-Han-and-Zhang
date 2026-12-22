# -*- coding: utf-8 -*-
"""时尚图像服装检测与解析演示系统 —— 图形界面（GUI）入口。

运行方式：
    python app.py

界面提供“打开图片 / 运行演示 / 批量处理 examples”三个操作，
左侧展示原图、检测结果、解析结果三联对比图，右侧展示检测框与
分割掩码叠加的最终结果图，结果自动保存到 results 目录。
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import (  # noqa: E402
    FashionDetector,
    FashionSegmenter,
    ImageCleaner,
    draw_detections,
    overlay_masks,
    build_composite,
)

APP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = APP_DIR / "results"
EXAMPLES_DIR = APP_DIR / "examples"


class FashionApp:
    """基于 Tkinter 的演示界面。"""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("时尚图像服装检测与解析演示系统")
        self.root.geometry("1120x720")

        self.detector: FashionDetector | None = None
        self.segmenter: FashionSegmenter | None = None
        self.cleaner = ImageCleaner(max_long_side=640)
        self.current_rgb: np.ndarray | None = None
        self.current_name: str | None = None
        self.current_records: list[dict] = []
        self._img_refs: list[ImageTk.PhotoImage] = []

        # 顶部操作栏
        top = ttk.Frame(root, padding=(10, 8))
        top.pack(fill="x")
        ttk.Button(top, text="打开图片", command=self.open_image).pack(side="left", padx=4)
        ttk.Button(top, text="运行演示", command=self.run_demo).pack(side="left", padx=4)
        ttk.Button(top, text="批量处理 examples", command=self.run_batch).pack(side="left", padx=4)
        ttk.Label(top, text="置信度阈值：").pack(side="left", padx=(16, 2))
        self.thresh = tk.StringVar(value="0.5")
        ttk.Entry(top, textvariable=self.thresh, width=6).pack(side="left")
        self.status = ttk.Label(top, text="正在初始化模型…", foreground="gray")
        self.status.pack(side="right", padx=8)

        # 结果展示区
        body = ttk.Frame(root, padding=10)
        body.pack(fill="both", expand=True)
        self.composite_label = ttk.Label(body, relief="groove")
        self.composite_label.pack(side="left", padx=6)
        self.final_label = ttk.Label(body, relief="groove")
        self.final_label.pack(side="right", padx=6)

        # 模型在界面就绪后再加载，避免阻塞窗口绘制
        self.root.after(120, self.load_models)

    # ---------- 模型 ----------
    def load_models(self) -> None:
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.detector = FashionDetector(score_threshold=0.5, device=device)
            self.segmenter = FashionSegmenter(device=device)
            self.status.config(text=f"模型已加载（{device}），请选择图片")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("模型加载失败", str(exc))
            self.status.config(text="模型加载失败")

    # ---------- 图片读取 ----------
    def open_image(self) -> None:
        path = filedialog.askopenfilename(
            title="选择时尚图片",
            initialdir=str(EXAMPLES_DIR if EXAMPLES_DIR.exists() else APP_DIR),
            filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if path:
            self.load_path(Path(path))

    def load_path(self, path: Path) -> None:
        # 数据清洗：解码校验、三通道 RGB、MD5 去重、统计、长边缩放
        records = self.cleaner.clean([path])
        self.current_records = records
        record = records[0]
        if not record["kept"]:
            messagebox.showerror("图片未通过清洗", f"{path.name}：{record['reason']}")
            return
        self.current_rgb = record["image_rgb"]
        self.current_name = path.name
        self.status.config(text=f"已打开：{path.name}（清洗通过）")

    # ---------- 推理与展示 ----------
    def run_demo(self) -> None:
        if self.current_rgb is None:
            messagebox.showinfo("提示", "请先选择图片")
            return
        if self.detector is None or self.segmenter is None:
            messagebox.showinfo("提示", "模型尚未加载完成，请稍候")
            return

        try:
            self.detector.score_threshold = float(self.thresh.get() or 0.5)
        except ValueError:
            self.detector.score_threshold = 0.5

        # 1. 目标检测
        detections = self.detector.detect(self.current_rgb)
        # 2. 服装解析（语义分割）
        pil_image = Image.fromarray(self.current_rgb)
        pred_mask = self.segmenter.segment(pil_image)

        detection_img = draw_detections(self.current_rgb, detections)
        segmentation_img = overlay_masks(self.current_rgb, pred_mask)
        final_img = overlay_masks(detection_img, pred_mask)
        composite = build_composite(
            self.current_rgb, detection_img, segmentation_img
        )

        # 3. 保存结果与清洗报告
        RESULTS_DIR.mkdir(exist_ok=True)
        self.cleaner.save_report(self.current_records, RESULTS_DIR / "cleaning_report.csv")
        stem = Path(self.current_name).stem
        cv2.imwrite(
            str(RESULTS_DIR / f"{stem}_composite.jpg"),
            cv2.cvtColor(composite, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            str(RESULTS_DIR / f"{stem}_result.jpg"),
            cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR),
        )

        self.show_image(self.composite_label, composite, max_w=600)
        self.show_image(self.final_label, final_img, max_w=380)

        labels = ", ".join(f"{d['label']}({d['score']:.2f})" for d in detections) or "无"
        self.status.config(
            text=f"{self.current_name}：检测到 {len(detections)} 个目标：{labels}"
        )

    def run_batch(self) -> None:
        if not EXAMPLES_DIR.exists():
            messagebox.showinfo("提示", "examples 目录不存在")
            return
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        images = sorted(p for p in EXAMPLES_DIR.rglob("*") if p.suffix.lower() in exts)
        if not images:
            messagebox.showinfo("提示", "examples 中没有图片")
            return
        all_records: list[dict] = []
        for idx, path in enumerate(images, start=1):
            self.load_path(path)
            if self.current_rgb is None:
                continue
            all_records.extend(self.current_records)
            self.run_demo()
            self.root.update_idletasks()
        self.cleaner.save_report(all_records, RESULTS_DIR / "cleaning_report.csv")
        kept, rejected = self.cleaner.summarize(all_records)
        self.status.config(
            text=f"批量完成：保留 {kept} 张，剔除 {rejected} 张，结果保存于 results/"
        )

    # ---------- 界面渲染 ----------
    def show_image(self, label: ttk.Label, rgb: np.ndarray, max_w: int) -> None:
        h, w = rgb.shape[:2]
        scale = min(1.0, max_w / w)
        nw, nh = int(w * scale), int(h * scale)
        pil = Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(pil)
        label.configure(image=tk_img, text="")
        label.image = tk_img
        self._img_refs.append(tk_img)


def main() -> None:
    root = tk.Tk()
    FashionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
