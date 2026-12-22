# -*- coding: utf-8 -*-
"""基于 Faster R-CNN (ResNet-50-FPN) 的服装相关目标检测器。

模型权重由 torchvision 提供，在 COCO 数据集上预训练；首次运行时自动下载，
之后缓存在本地 ``~/.cache/torch/hub/checkpoints`` 目录。

对应课程 PPT 第 3 章 3.1 节“基于边界框的检测”中的目标检测示例。
"""

from __future__ import annotations

import numpy as np
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor

# COCO 数据集 91 个类别标签（索引与模型输出 label 一一对应）
COCO_CLASSES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
    "N/A", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "N/A",
    "backpack", "umbrella", "N/A", "N/A", "handbag", "tie", "suitcase",
    "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "N/A", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog",
    "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "N/A", "N/A", "toilet", "N/A", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "N/A", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

# 与时尚/服装直接相关的 COCO 类别 id：
# person(1)、backpack(27)、umbrella(28)、handbag(31)、tie(32)、
# suitcase(33)、bottle(44)。与课程 PPT 示例保持一致。
FASHION_LABEL_IDS = {1, 27, 28, 31, 32, 33, 44}


class FashionDetector:
    """封装 Faster R-CNN 检测模型，输入 RGB 图像，输出检测框列表。"""

    def __init__(self, score_threshold: float = 0.5, device: str | None = None):
        self.score_threshold = score_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # weights="COCO_V1" 加载 torchvision 官方在 COCO 上预训练的权重
        self.model = fasterrcnn_resnet50_fpn(weights="COCO_V1")
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def detect(self, image_rgb: np.ndarray) -> list[dict]:
        """对单张 RGB 图像执行检测。

        参数:
            image_rgb: ``H x W x 3`` 的 uint8 数组，通道顺序为 RGB。

        返回:
            检测结果列表，每项包含:
            - ``box``: ``[x1, y1, x2, y2]`` 整数边界框；
            - ``score``: 置信度浮点数；
            - ``label``: 可读类别名；
            - ``label_id``: 类别 id。
        """
        tensor = to_tensor(image_rgb).to(self.device)
        predictions = self.model([tensor])[0]

        boxes = predictions["boxes"].cpu().numpy()
        scores = predictions["scores"].cpu().numpy()
        labels = predictions["labels"].cpu().numpy()

        results: list[dict] = []
        for box, score, label_id in zip(boxes, scores, labels):
            label_id = int(label_id)
            if score < self.score_threshold:
                continue
            if label_id not in FASHION_LABEL_IDS:
                continue
            results.append(
                {
                    "box": box.astype(int),
                    "score": float(score),
                    "label": COCO_CLASSES[label_id],
                    "label_id": label_id,
                }
            )
        return results
