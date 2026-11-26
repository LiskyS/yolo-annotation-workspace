# YOLO Learning & Annotation Workspace (Ultralytics)

A hands-on Ultralytics YOLO workspace for training, inference, webcam demos, OpenCV experiments, and solar radio spectrogram annotation practice.

## 项目简介

本仓库是一个用于学习与练习的 Ultralytics YOLO 工作区，而不是可直接交付的产品。它把“跑通训练/推理流程”“摄像头实时检测”“OpenCV 小实验”“太阳射电频谱标注素材”集中放在同一个目录中，便于对照脚本和数据逐步实验。

主要内容：

- **训练与推理脚本**：`mytrain.py` 在 `data.yaml` 上训练 YOLO11n；`mypredict.py` 对图片目录做批量预测；`camerashow.py` 用 YOLOv8s 调用摄像头实时检测。
- **OpenCV 练习**：`demo.py` 对 `qipan.png` 做灰度化、Canny 边缘检测和概率霍夫直线检测。
- **太阳射电频谱素材**：`2022/`、`2023/` 保存太阳射电动态频谱图，图中已烧录红色检测框和类别文字（如 `typeII`、`typeIII`）；`data.yaml` 定义了 `typeI`、`typeII`、`typeIII` 三个类别。
- **标注素材与工具**：`2023/` 中有 Labelme 格式的 JSON 标注；根目录的 `labelImg.zip` 是 Windows 版 labelImg 标注工具包。
- **官方小数据集**：`datasets/coco8` 与 `datasets/coco128` 用于快速跑通训练/验证流程。
- **训练记录**：`runs/detect/train*` 保留了 9 次训练的参数、曲线和权重。

当前工作区最明显的问题是：`2022/` 只有图片没有 YOLO 标签，`2023/` 的标注类别又与 `data.yaml` 不一致，因此训练配置尚未形成可用的闭环；具体见“已知限制”。

## 目录结构

```text
yolo-annotation-workspace/
├─ .gitignore
├─ labelImg.zip                       # labelImg.exe + 示例标注数据（约 12.8 MiB）
└─ deeplearning/                      # 工作目录：以下脚本均以该目录为当前目录运行
   ├─ mytrain.py                      # YOLO11n 训练：data.yaml，1 epoch，batch=16，imgsz=640
   ├─ mypredict.py                    # YOLO11n 批量预测：source=ultralytics\assets，save=True
   ├─ camerashow.py                   # YOLOv8s 摄像头实时检测，ESC 退出
   ├─ demo.py                         # OpenCV Canny + HoughLinesP 直线检测（qipan.png）
   ├─ homework.py                     # 空文件（练习占位）
   ├─ data.yaml                       # 3 类检测配置：path=./2022，train/val 均为 .
   ├─ 2022.cache                      # YOLO 标签缓存（旧机器的绝对路径，0 个标签）
   ├─ 2022/                           # 22 张频谱图（红框/类别已烧录进像素，无标签）
   ├─ 2023/                           # 27 张图（同样带烧录框）+ 10 个 JSON（8 标注 + 2 事件清单）
   ├─ datasets/
   │  ├─ coco8/                       # COCO8：4 张 train + 4 张 val，含标签
   │  └─ coco128/                     # COCO128：128 张 train2017 图片，含标签
   ├─ runs/
   │  └─ detect/                      # train、train2 … train9 共 9 次训练输出（约 92.9 MB）
   ├─ yolo11n.pt                      # YOLO11n COCO 预训练权重（约 5.4 MiB）
   ├─ yolov8s.pt                      # YOLOv8s COCO 预训练权重（约 21.5 MiB）
   └─ flower.png、qipan.png、shape.png # 零散练习素材；demo.py 使用 qipan.png
```

原工作区中的第三方源码目录 `deeplearning/ultralytics-8.3.163/`（约 65 MB）未随仓库提供，对应版本为 **Ultralytics 8.3.163**；安装方式见下文。

## 环境与安装

### 1. Python 与依赖

- 建议 Python 3.10 / 3.11；仓库没有固定 Python 版本。
- 仓库**没有 `requirements.txt`**，依赖由脚本中的 `import` 推导而来。
- 训练建议使用 NVIDIA GPU；`mytrain.py` 未显式指定 `device`，Ultralytics 会自动选择可用设备。

Windows PowerShell 示例：

```powershell
cd deeplearning
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install "ultralytics==8.3.163" opencv-python numpy
```

`ultralytics` 会一并安装 PyTorch、torchvision、Pillow、matplotlib 等依赖。如果需要 GPU 版 PyTorch，请先按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 的说明安装与本机 CUDA 匹配的 `torch`/`torchvision`，再安装上述包。

如需使用与原来完全一致的 Ultralytics 源码，可获取 8.3.163 版本的源码目录（原目录名为 `ultralytics-8.3.163`），进入该目录执行：

```powershell
pip install -e .
```

### 2. 标注工具

`labelImg.zip` 是 Windows 版 labelImg 工具包，解压后直接运行 `labelImg.exe`，不需要 Python 环境。压缩包内的 `data/` 还带有若干示例标注，但其类别为 `capacitor`、`terminal`、`connector`，与本项目的太阳射电类别无关；标注前请把预定义类别改为 `typeI`、`typeII`、`typeIII`。

### 3. 运行位置

所有脚本都使用相对路径（如 `yolo11n.pt`、`data.yaml`、`qipan.png`），请在 `deeplearning/` 目录下执行：

```powershell
cd deeplearning
```

## 运行/训练/推理方式

### 1. 训练

```powershell
cd deeplearning
python mytrain.py
```

`mytrain.py` 的实际参数：

| 参数 | 值 |
| --- | --- |
| 模型 | `yolo11n.pt` |
| 数据 | `data.yaml` |
| epochs | 1 |
| batch | 16 |
| imgsz | 640 |
| workers | 8 |
| cache / amp | `False` / `False` |

训练输出写入 `runs/detect/train*/`（下一次运行会递增编号），包含 `args.yaml`、`results.csv`、曲线图和 `weights/best.pt`、`weights/last.pt`。

> 注意：`data.yaml` 指向的 `2022/` 没有标签文件，当前直接训练不会得到有效模型（已有记录的 mAP 全为 0），详见“已知限制”。

### 2. 批量推理

```powershell
python mypredict.py
```

`mypredict.py` 使用 `yolo11n.pt`，`source` 写死为相对路径 `ultralytics\assets`，并把结果保存到 `runs/detect/predict*/`。该目录原本位于未入库的 Ultralytics 源码中，现在通常不存在；运行前请把 `source` 改成自己的图片目录，例如：

```python
source=r"2022"
```

### 3. 摄像头实时检测

```powershell
python camerashow.py
```

使用 `yolov8s.pt` 和 `source=0`（默认摄像头），逐帧调用 `result.plot()` 并用 OpenCV 显示；按 `Esc` 退出。需要本机摄像头和可用的图形界面。

### 4. OpenCV 练习

```powershell
python demo.py
```

读取 `qipan.png`，依次执行灰度化、Canny 边缘检测、概率霍夫直线检测，并显示原图与检测结果，按任意键关闭窗口。

### 5. 使用命令行训练/推理

安装 Ultralytics 后也可以直接使用 CLI（在 `deeplearning/` 下执行）：

```powershell
# 用 COCO8 跑通一次训练
yolo detect train data=coco8.yaml model=yolo11n.pt epochs=3 imgsz=640

# 用已有权重预测 COCO8 验证集
yolo detect predict model=runs\detect\train2\weights\best.pt source=datasets\coco8\images\val save=True

# 按 data.yaml 训练（需要先补齐标签）
yolo detect train data=data.yaml model=yolo11n.pt epochs=10 imgsz=640 batch=16
```

`coco8.yaml`/`coco128.yaml` 是 Ultralytics 内置的数据集配置。若 Ultralytics 的 `datasets_dir` 没有指向本工作区的 `datasets/`，请把它改为 `deeplearning/datasets`，或在命令中改用绝对路径。

### 6. 标注与数据组织建议

1. 解压并运行 `labelImg.exe`，打开 `2022/`，选择 YOLO 格式（或 PascalVOC 格式）。
2. 把类别设为 `typeI`、`typeII`、`typeIII`，逐张框出射电暴区域。
3. 建议整理为 Ultralytics 常用结构：

```text
2022/
├─ images/train/
└─ labels/train/
```

4. 相应修改 `data.yaml`：

```yaml
path: ./2022
train: images/train
val: images/train
nc: 3
names:
  0: typeI
  1: typeII
  2: typeIII
```

5. `2023/` 的 Labelme JSON 需要先转换为 YOLO txt，并把 `tv`/`vase`/`chair` 映射为射电类别后才能参与训练。

## 数据与权重说明

### 随仓库提供的文件

| 路径 | 规模 | 说明 |
| --- | --- | --- |
| `deeplearning/yolo11n.pt` | 约 5.4 MiB | YOLO11n COCO 80 类预训练权重，用于 `mytrain.py` / `mypredict.py` |
| `deeplearning/yolov8s.pt` | 约 21.5 MiB | YOLOv8s COCO 80 类预训练权重，用于 `camerashow.py` |
| `deeplearning/2022/` | 22 张 PNG，约 3.5 MB | 太阳射电动态频谱图（1000×610）；红色检测框和类别文字已烧录进像素，**没有独立标签文件** |
| `deeplearning/2023/` | 27 张 PNG + 10 个 JSON，约 5.8 MB | 频谱图同样带烧录框；另有 8 个 Labelme 标注 JSON 与 2 个事件清单，详见下 |
| `deeplearning/2022.cache` | 5.2 KB | 旧的 YOLO 标签缓存：22 条记录、0 个标签，内含 `G:\deeplearning\2022\...` 旧绝对路径 |
| `deeplearning/datasets/coco8/` | 8 张图 + 8 个标签 | Ultralytics COCO8 小数据集（4 train / 4 val），另含 `.cache` 与 LICENSE/README |
| `deeplearning/datasets/coco128/` | 128 张图 + 128 个标签 | Ultralytics COCO128（train2017），另含 `.cache`、LICENSE、README |
| `deeplearning/runs/` | 约 92.9 MB | 9 次训练输出，含 14 个 `.pt` 权重（每个约 5.2 MiB）及曲线、混淆矩阵、`results.csv` |
| `labelImg.zip` | 约 12.8 MiB | labelImg.exe 与示例标注；示例类别与本项目无关 |

`2023/` 中的 10 个 JSON 分为两类：

- **8 个 Labelme 格式标注**（`shapes` 字段）：共 8 个矩形框，类别为 `tv`×6、`vase`×1、`chair`×1；其中 1 个文件没有任何框。`imagePath` 指向同目录的 `.PNG` 图片。
- **2 个事件清单**：`20230101015355...V1A.json` 与 `...V1A1.json` 内容完全相同（互为副本），均为 26 条事件记录，字段包括 `start_time`、`end_time`、`event_type`、`start_freq`、`end_freq`、`B`、`R_B`、`yita`、`filename`；事件类型为 `typeIII`×24、`typeII`×2。

`2022/` 与 `2023/` 的图片文件名形如 `Z_NAFP_C_WARN-..._SOLA_LJ_RADI_L0_..._CBSM-_ZXGC_NCSW_V1A.PNG`，内容是 100–600 MHz 范围内的太阳射电动态频谱；这些图片没有配套的采集说明或数据授权文件。

抽查的 `2022/`、`2023/` 图片均能看到红色矩形框和 `typeII`/`typeIII` 类别文字，它们已经绘制在图像像素中，不是独立的 YOLO 标签文件。用这些图直接训练时，红框本身也会作为图像内容被模型学习。

### 训练记录

`runs/detect/` 下共有 9 个目录：

| 目录 | 数据配置 | epochs | 最后一行 mAP50-95 |
| --- | --- | --- | --- |
| `train` | coco8.yaml | — | 仅有 `args.yaml`，无结果 |
| `train2` | coco8.yaml | 10 | 0.621 |
| `train3` | coco8.yaml | 30 | 0.526 |
| `train4` | coco128.yaml | 10 | 0.505 |
| `train5` | `'0'`（异常配置） | — | 仅有 `args.yaml`，无结果 |
| `train6` | data.yaml | 10 | 0.000 |
| `train7` | data.yaml | 100 | 0.000 |
| `train8` | data.yaml | 1 | 0.000 |
| `train9` | data.yaml | 1 | 0.000 |

前三组非零结果来自官方 COCO 小数据集，只用于验证训练流程；`data.yaml` 的四次训练因缺少标签，mAP 全为 0，不能作为模型效果依据。

### 未入库的目录

| 路径 | 规模 | 原因 | 替代方式 |
| --- | --- | --- | --- |
| `deeplearning/ultralytics-8.3.163/` | 约 65 MB | 第三方库源码，不应重复纳入项目仓库 | 从 Ultralytics 官方仓库获取 8.3.163 版本，或直接 `pip install ultralytics==8.3.163` |

除此之外，仓库未删减其他大文件；`runs/`（约 92.9 MB）仍随仓库保留，因此仓库总体积约 149.5 MB。

## 已知限制

1. **`2022/` 没有独立标签，训练无效**：`data.yaml` 的 `train` 与 `val` 都指向 `2022/`，但该目录只有 22 张图片、没有 `.txt` 标签；图中的红框和类别文字只是像素，不能当作训练标签。`2022.cache` 也记录了“22 张图、0 个标签”。`train6`–`train9` 的 mAP 全为 0 正是这一原因，不能据此评估模型。
2. **训练集与验证集相同**：`train: .` 与 `val: .` 共用同一目录，即使补上标签也无法得到独立验证结果；应划分 train/val。
3. **`2023/` 标注不可直接用于 `data.yaml`**：8 个 Labelme JSON 的类别是 `tv`/`vase`/`chair`，与 `typeI`/`typeII`/`typeIII` 不匹配，且与图中烧录的红框标签不一致；格式也是 Labelme JSON 而非 YOLO txt，需要人工复核、转换和重新映射类别。27 张图中只有 8 个有 JSON。
4. **两个事件清单 JSON 不是严格合法 JSON**：文件末尾 `]` 前存在多余逗号，直接 `json.load()` 会报 `Expecting value`；需要先修正格式，或用容错方式解析。两份文件内容重复。
5. **`mypredict.py` 的输入路径已失效**：`source=r"ultralytics\assets"` 依赖未入库的 Ultralytics 源码目录；删除该目录后需改为本地图片目录。
6. **图片扩展名与实际格式不一致**：`2022/`、`2023/` 的 `.PNG` 文件实际是 JPEG 字节（文件头为 `FF D8 FF`）。PIL/OpenCV/YOLO 通常能按内容读取，但部分严格按扩展名判断的工具会报错，必要时可批量改名或转换。
7. **`2022.cache` 是过期缓存**：其中保存的是另一台机器上的绝对路径（`G:\deeplearning\2022\...`）。补标签后建议删除该缓存，让 Ultralytics 重新生成，避免旧路径/旧标签干扰。
8. **依赖与入口不完整**：没有 `requirements.txt`、测试或 CI；`homework.py` 为空文件；脚本把模型、epochs、路径写死在代码里；`camerashow.py` 依赖 Windows 摄像头和 OpenCV 窗口。
9. **仓库偏大**：`runs/` 与 `datasets/` 让仓库达到约 149.5 MB，且包含 14 个训练权重文件；若用于公开发布，建议用 Git LFS 或只保留一两个代表性权重。
10. **数据来源与许可不明**：太阳射电观测数据、`2022/`/`2023/` 图片的采集来源与再分发条件未在仓库中说明；`datasets/coco8`、`coco128` 自带 Ultralytics 的 GPL-3.0 LICENSE。公开或商用前请确认数据授权。

## 许可说明

仓库未附带项目级 LICENSE。Ultralytics 代码与预训练权重遵循其 AGPL-3.0 许可；`datasets/coco8`、`datasets/coco128` 内含 Ultralytics 的 GPL-3.0 LICENSE；太阳射电数据的授权情况需另行确认。
