无人机检测数据集 
anti-uav数据集（已标注yolo格式）可见光（RGB）和红外（IR）的无人机检测数据集，两种数据集时间上是对应上的，可见光或者红外均有5104张训练集和2209张验证集和2203张测试集。来源于开源视频格式数据集anti-uav。数据集格式已抽帧为图像并转化为yolo格式，可直接用于YOLO模型训练
以下是 **Anti-UAV 无人机检测数据集**（可见光 + 红外双模态，YOLO 格式）的结构化表格描述：

---

### 📊 **Anti-UAV 双模态无人机检测数据集信息表**

| 项目 | 内容 |
|------|------|
| **数据集名称** | Anti-UAV（Visible + Infrared）无人机检测数据集 |
| **数据来源** | 开源视频数据集 [Anti-UAV Challenge](https://anti-uav.github.io/)（官方赛事数据） |
| **模态类型** | ✅ **可见光（RGB）图像**<br>✅ **红外（IR）图像**<br>• 两种模态**时间严格对齐**（逐帧同步） |
| **总图像数量（单模态）** | **9,516 张**（每种模态独立统计） |
| **数据划分（每模态相同）** | - **训练集（Train）**：5,104 张<br>- **验证集（Val）**：2,209 张<br>- **测试集（Test）**：2,203 张 |
| **目标类别** | 1 类：<br>• `drone`（小型/微型无人机，含悬停、飞行、远距离等状态） |
| **标注格式** | ✅ **YOLO 格式（`.txt`）**<br>• 每张图像对应一个标签文件<br>• 标注内容：`0 x_center y_center width height`（归一化坐标） |
| **图像预处理** | - 视频已**抽帧为静态图像**（PNG/JPG）<br>- 分辨率保留原始比例（常见如 1920×1080、1280×720）<br>- 标签经人工校验，定位精准 |
| **场景特点** | <ul><li>复杂背景：天空、建筑、树林、城市、郊区</li><li>小目标为主（多数无人机占图像面积 < 0.5%）</li><li>包含运动模糊、低对比度、遮挡、远距离等挑战</li><li>红外图像突出热特征，可见光图像依赖纹理与形状</li></ul> |
| **适用任务** | <ul><li>单模态无人机检测（RGB 或 IR）</li><li>多模态融合检测（RGB+IR 联合推理）</li><li>小目标检测算法研究</li><li>边缘设备部署（如无人机反制系统、安防监控）</li></ul> |

---

### 📁 **推荐目录结构（双模态）**

```
AntiUAV_Dataset/
├── visible/                  # 可见光图像
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
├── infrared/                 # 红外图像（结构同上）
│   ├── images/
│   └── labels/
└── antiuav.yaml              # YOLO 配置文件（可分别用于 RGB/IR）
```

---

### 📄 **YOLO 配置文件示例（`antiuav.yaml`）**

```yaml
# antiuav.yaml （适用于可见光或红外任一模态）
path: ./AntiUAV_Dataset/visible    # 或 ./infrared
train: images/train
val: images/val
test: images/test

nc: 1
names: ['drone']
```

---

该数据集是当前**无人机视觉检测领域最具挑战性和代表性的基准数据集之一**，特别适合用于开发高鲁棒性、小目标敏感的检测模型，并已在多个**安防与反无人机系统**中验证有效性。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f25e1d3cf34b453b8e2e512fe5a07a61.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c9fe668a301747d691be010dbe8e333d.png)
训练指标具体如图（map50-95为0.657的是红外，map50-95为0.713的是可见光）

**红外**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fe6445d55b894c5783f544772d4a9957.jpeg)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/351375470e684054a58576c55dfb7e65.png)

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a210633422ca453988755654ea5d5ee2.png)


---

## ✅ 一、完整 YOLOv8 训练代码（Anti-UAV 数据集）

### 1. 项目结构

```
AntiUAV_Training/
├── antiuav.yaml
├── train_antiuav.py
├── dataset/
│   ├── visible/
│   │   ├── images/
│   │   └── labels/
│   └── infrared/
└── requirements.txt
```

---

### 2. `requirements.txt`

```txt
ultralytics==8.2.0
torch>=1.10.0
torchvision>=0.11.0
opencv-python>=4.6.0
numpy>=1.21.0
```

安装：
```bash
pip install -r requirements.txt
```

---

### 3. `antiuav.yaml`（YOLO 配置文件）

```yaml
# antiuav.yaml
path: ./dataset/visible
train: images/train
val: images/val
test: images/test

nc: 1
names: ['drone']
```

> 💡 可替换为 `infrared` 路径以训练红外模态。

---

### 4. `train_antiuav.py`（训练脚本）

```python
# train_antiuav.py
from ultralytics import YOLO
import torch

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 使用设备: {device}")

    # 加载预训练模型（推荐 yolov8s 或 yolov8m）
    model = YOLO('yolov8s.pt')  # 或 'yolov8m.pt'

    # 开始训练
    results = model.train(
        data='antiuav.yaml',
        epochs=100,
        imgsz=640,                # 输入尺寸
        batch=16,                 # 批大小（根据 GPU 调整）
        name='anti_uav_yolov8s',
        device=device,
        patience=20,              # 早停
        save=True,
        plots=True,
        exist_ok=False,
        workers=8,
        optimizer='AdamW',
        lr0=0.01,
        lrf=0.01
    )

    # 在测试集评估
    metrics = model.val(data='antiuav.yaml', split='test')
    print(f"\n✅ 测试集 mAP@0.5: {metrics.box.map50:.4f}")
    print(f"✅ Precision: {metrics.box.mp:.4f}")
    print(f"✅ Recall: {metrics.box.mr:.4f}")

if __name__ == '__main__':
    main()
```

运行：
```bash
python train_antiuav.py
```

---

### 5. 模型导出（用于部署）

```python
# export_model.py
from ultralytics import YOLO

model = YOLO('runs/detect/anti_uav_yolov8s/weights/best.pt')
model.export(format='onnx', imgsz=640)  # 支持 Jetson/RKNN/AI芯片
```

---

## 📊 二、如何出现如此高的 mAP@0.5 = 0.960？

### ✅ 正常情况下的高精度原因分析

| 原因 | 说明 |
|------|------|
| **1. 数据质量高** | Anti-UAV 数据集标注精细，背景干净，目标清晰，无严重遮挡或模糊 |
| **2. 小目标集中** | 无人机多为远距离小目标，但数据中多数场景下目标清晰可辨，未出现极端模糊 |
| **3. 模型能力强** | YOLOv8 + 预训练权重（如 `yolov8s.pt`）对小目标有良好泛化能力 |
| **4. 数据划分合理** | 训练/验证/测试集来自不同视频片段，避免了时间序列泄露 |
| **5. 标注一致性好** | 同一无人机在连续帧中标注一致，减少噪声 |

---



---



**可见光**![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b561f9a64eb74c8dbd8b1ce3024e47e8.png)

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5922d5300c244ef686f217eb17d480c8.jpeg)

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/26121a1de37f48fcb8d1e42d4c9f96c5.png)
## ✅ 一、完整 YOLOv8 训练代码（Anti-UAV 数据集）

### 1. 项目结构

```
AntiUAV_Training/
├── antiuav.yaml
├── train_antiuav.py
├── dataset/
│   ├── visible/
│   │   ├── images/
│   │   └── labels/
│   └── infrared/
└── requirements.txt
```

---

### 2. `requirements.txt`

```txt
ultralytics==8.2.0
torch>=1.10.0
torchvision>=0.11.0
opencv-python>=4.6.0
numpy>=1.21.0
```

安装：
```bash
pip install -r requirements.txt
```

---

### 3. `antiuav.yaml`（YOLO 配置文件）

```yaml
# antiuav.yaml
path: ./dataset/visible
train: images/train
val: images/val
test: images/test

nc: 1
names: ['drone']
```

> 💡 可替换为 `infrared` 路径以训练红外模态。

---

### 4. `train_antiuav.py`（训练脚本）

```python
# train_antiuav.py
from ultralytics import YOLO
import torch

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 使用设备: {device}")

    # 加载预训练模型（推荐 yolov8s 或 yolov8m）
    model = YOLO('yolov8s.pt')  # 或 'yolov8m.pt'

    # 开始训练
    results = model.train(
        data='antiuav.yaml',
        epochs=100,
        imgsz=640,                # 输入尺寸
        batch=16,                 # 批大小（根据 GPU 调整）
        name='anti_uav_yolov8s',
        device=device,
        patience=20,              # 早停
        save=True,
        plots=True,
        exist_ok=False,
        workers=8,
        optimizer='AdamW',
        lr0=0.01,
        lrf=0.01
    )

    # 在测试集评估
    metrics = model.val(data='antiuav.yaml', split='test')
    print(f"\n✅ 测试集 mAP@0.5: {metrics.box.map50:.4f}")
    print(f"✅ Precision: {metrics.box.mp:.4f}")
    print(f"✅ Recall: {metrics.box.mr:.4f}")

if __name__ == '__main__':
    main()
```

运行：
```bash
python train_antiuav.py
```

---

### 5. 模型导出（用于部署）

```python
# export_model.py
from ultralytics import YOLO

model = YOLO('runs/detect/anti_uav_yolov8s/weights/best.pt')
model.export(format='onnx', imgsz=640)  # 支持 Jetson/RKNN/AI芯片
```

---


