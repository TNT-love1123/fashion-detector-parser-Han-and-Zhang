# 基于预训练模型的时尚图像服装检测与解析演示系统

**课程：** 人工智能程序设计
**学院：** 计算机与人工智能学院
**成员一：** 张纯 / 2404300134（人工智能 12401）
**成员二：** 韩锦萍 / 2404300208（人工智能 12402）
**指导教师：** 杨凯

源代码仓库（公开）：https://github.com/TNT-love1123/Final-Assignment-for-AI-Programming-Design-of-Han-and-Zhang.git

---

## 一、项目简介

本项目对应课程教材第 3 章“基础时尚智能技术”中的**服装检测**与**服装解析**内容，
调用 PyTorch torchvision 提供的两个预训练模型，对时尚图片完成端到端演示：

1. **目标检测（服装检测）**：使用 Faster R-CNN（ResNet-50-FPN）定位图像中的人物
   及背包、手提包、领带、雨伞等时尚相关目标，输出边界框与置信度；
2. **语义分割（服装解析）**：使用 DeepLabV3（ResNet-50）对图像进行逐像素分类，
   得到人物/服装穿着区域的像素级掩码；
3. **结果叠加可视化**：将检测框与分割掩码叠加到原图上，生成三联对比图与最终
   结果图，便于直观评估检测与解析效果。

输入一张时尚图片，即可输出同时带有检测框和服装分割结果的图片。

## 二、系统流程

```
时尚图片
   │
   ├─► 数据清洗 ───────────► 解码校验 / RGB 统一 / MD5 去重 / 统计报告 / 长边缩放
   │
   ├─► Faster R-CNN 检测 ──► 边界框 + 类别 + 置信度
   │
   ├─► DeepLabV3 分割 ─────► 逐像素类别掩码
   │
   └─► 可视化叠加 ────────► 三联对比图 / 最终结果图 / 总览拼图
```

## 三、目录结构

```
fashion-detector-parser/
├── app.py                   # 图形界面入口（Tkinter，可选）
├── main.py                  # 主程序入口（命令行调用）
├── requirements.txt         # Python 依赖清单
├── README.md                 # 项目说明（本文件）
├── src/
│   ├── __init__.py
│   ├── cleaner.py            # 数据清洗：解码校验、RGB 统一、MD5 去重、统计报告、缩放
│   ├── detector.py           # Faster R-CNN 服装检测器封装
│   ├── segmenter.py         # DeepLabV3 服装解析（语义分割）封装
│   └── visualize.py         # 检测框 / 掩码绘制与拼图工具
├── examples/                # 测试图片（5 张不同风格时尚照片）
│   ├── fashion1.jpg
│   ├── fashion2.jpg
│   ├── fashion3.jpg
│   ├── fashion4.jpg
│   └── fashion5.jpg
└── results/                 # 输出结果图片（运行后生成）
    ├── cleaning_report.csv    # 数据清洗报告（分辨率 / 通道 / 亮度 / MD5 / 是否保留）
    ├── *_composite.jpg       # 原图 / 检测 / 解析 三联对比图
    ├── *_result.jpg          # 检测框 + 分割掩码叠加的最终结果图
    └── overview.jpg          # 全部样例的网格总览拼图
```

## 四、运行环境

- Python 3.9 ~ 3.12
- 操作系统：Windows / macOS / Linux 均可
- 硬件：CPU 即可完成推理；有 NVIDIA GPU 并安装 CUDA 版 PyTorch 时会自动使用 GPU 加速
- 主要依赖：torch、torchvision、opencv-python-headless、Pillow、numpy、matplotlib

## 五、安装与运行步骤

### 1. 准备 Python 环境（建议使用虚拟环境）

Windows（PowerShell）：

```powershell
python -m venv venv
.\venv\Scripts\activate
```

macOS / Linux：

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 运行演示（方式一：图形界面，推荐用于答辩演示）

图形界面基于 Python 自带的 Tkinter，无需额外安装依赖：

```bash
python app.py
```

界面操作：
- **打开图片**：选择本地时尚图片（也可直接选 `examples/` 中的样例）；
- **运行演示**：一键完成目标检测与语义分割，左侧显示原图 / 检测 / 解析三联对比图，右侧显示检测框与掩码叠加的最终结果；
- **批量处理 examples**：依次处理样例目录下全部图片；
- 结果图自动保存到 `results/`，顶部可调整置信度阈值。

### 3. 运行演示（方式二：命令行）

处理 `examples/` 目录下全部图片，结果写入 `results/`：

```bash
python main.py --input examples --output results
```

处理单张图片：

```bash
python main.py --input examples/fashion1.jpg --output results
```

调整检测置信度阈值（默认 0.5，低于该值的检测框被丢弃）：

```bash
python main.py --input examples --output results --score-thresh 0.6
```

> 首次运行时，torchvision 会自动下载 Faster R-CNN 与 DeepLabV3 的预训练权重
> （约 160 MB / 个）并缓存到本地；之后再次运行不再重复下载。

### 4. 查看结果

运行结束后，在 `results/` 目录中查看：

- `fashionX_composite.jpg`：原图、目标检测、服装解析三联对比；
- `fashionX_result.jpg`：检测框与分割掩码叠加的最终效果图；
- `overview.jpg`：全部样例的网格总览拼图。

## 六、关键实现说明

### 6.0 数据清洗（cleaner.py）

在检测与分割之前，对输入图片执行统一清洗与校验：

1. 强制解码打开图片，损坏或无法解码的样本予以剔除；
2. 统一转换为三通道 RGB，记录原始色彩模式，色彩模式异常的样本剔除；
3. 按文件字节 MD5 哈希去除内容重复的图片；
4. 统计分辨率、通道数与平均亮度，写入 CSV 清洗报告便于核查；
5. 等比缩放至长边不超过 640 像素，控制推理体积。

清洗报告字段：文件名、原始模式、宽度、高度、通道数、平均亮度、MD5、是否保留、剔除原因。

### 6.1 服装检测（detector.py）

- 模型：`torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="COCO_V1")`；
- 输入为 RGB 图像张量（像素值归一化到 [0, 1]），模型输出 `boxes / scores / labels`；
- 保留置信度不低于阈值、且属于时尚相关类别的检测结果：
  `person`、`backpack`、`umbrella`、`handbag`、`tie`、`suitcase`、`bottle`；
- 检测框以绿色矩形绘制，标签栏显示类别名与置信度。

### 6.2 服装解析（segmenter.py）

- 模型：`torchvision.models.segmentation.deeplabv3_resnet50(
  weights="COCO_WITH_VOC_LABELS_V1")`；
- 预处理：缩放 → 张量化 → ImageNet 均值方差标准化；
- 后处理：对输出在通道维取 `argmax`，得到逐像素类别编号图；
- 可视化：按类别配色半透明叠加，人物区域轮廓用蓝色描边突出。

### 6.3 可视化（visualize.py）

- `draw_detections`：绘制检测框与置信度标签；
- `overlay_masks`：将分割掩码按类别配色叠加到原图；
- `build_composite`：生成原图 / 检测 / 解析三联对比图；
- `build_overview_grid`：将多张结果拼成网格总览图。

## 七、演示结果

| 样例 | 检测结果 | 解析结果 |
| --- | --- | --- |
| fashion1.jpg | 人物 1 个，置信度 1.00 | 人物服装穿着区域完整掩码 |
| fashion2.jpg | 人物 0.99，配饰 0.83 | 人物轮廓与下装区域掩码 |
| fashion3.jpg | 主体人物及背景行人、雨伞 | 主体人物区域掩码 |
| fashion4.jpg | 人物 1.00 | 人物半身轮廓掩码 |
| fashion5.jpg | 人物 1.00 | 人物上半身与外套掩码 |

结果总览拼图如下（每格从左到右依次为原图、检测结果、解析结果）：

![检测与解析结果总览](results/overview.jpg)

更多结果图片见 `results/` 目录。

## 八、不足与改进方向

1. 预训练模型基于 COCO / VOC 通用数据集，服装细分类别（上衣、裤子、裙装等）
   区分能力有限，后续可在 ModaNet、DeepFashion 等时尚数据集上微调；
2. 复杂背景、遮挡与多人场景下，检测框与分割轮廓仍存在漏检、错检；
3. 可进一步引入关键点检测、服装属性预测与虚拟试衣等模块，形成完整的时尚
   智能分析流程。

## 九、上传到 GitHub 公开仓库的方法

1. 在 GitHub 网页端新建一个 Public 仓库（例如命名 `fashion-detector-parser`）；
2. 在本项目根目录执行：

```bash
git init
git add .
git commit -m "基于预训练模型的时尚图像服装检测与解析演示系统"
git branch -M main
git remote add origin https://github.com/<你的用户名>/fashion-detector-parser.git
git push -u origin main
```

3. 推送成功后，将仓库地址回填到本 README 顶部、课程论文与答辩 PPT 中。
