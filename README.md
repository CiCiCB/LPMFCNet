# LPMFCNet: Lightweight Progressive Multi-scale Feature Complementary Network for Salient Object Detection

## 项目介绍
LPMFCNet是一个轻量级的显著性目标检测网络，主要针对遥感图像等场景进行显著性目标识别。该网络基于MobileNetV3作为骨干网络，通过渐进式多尺度特征互补机制提高检测精度。

## 主要特点
- **轻量级设计**：采用MobileNetV3作为骨干网络，减少参数量和计算量
- **渐进式特征融合**：通过NonLocalBlock和RFM(Redundancy Feature Module)等模块实现多尺度特征融合
- **多数据集支持**：支持ORSSD、EORSSD、ors-4199、RSISOD等多种遥感图像数据集
- **端到端训练**：支持端到端的模型训练和测试
- **特征可视化**：提供多种特征图可视化方式，便于理解模型工作原理

## 项目结构
```
LPMFCNet/
├── model/                  # 模型定义目录
│   ├── LPMFCNet_models.py  # 网络模型定义
│   ├── mobilenet_V3.py     # MobileNetV3骨干网络
│   └── mobilenetv3-large.pth  # 预训练权重
├── dataset/                # 数据集目录
│   └── ORSSD/              # ORSSD数据集（示例）
│       ├── train/          # 训练数据
│       │   ├── image/      # 训练图像
│       │   └── gt/         # 训练标签
│       └── test/           # 测试数据
│           ├── image/      # 测试图像
│           └── gt/         # 测试标签
├── models/                 # 训练好的模型存储目录
│   └── LPMFCNet_MOB/       # 训练好的MobileNet版本模型
├── evaluation/             # 评估工具
│   ├── metric.py           # 评估指标实现
│   └── eval_from_imgs.py   # 图像评估脚本
├── pytorch_iou/            # IoU损失实现
├── LPMFCNet-logs/          # TensorBoard日志目录
├── LPMFCNet_train.py       # 训练脚本
├── LPMFCNet_test.py        # 测试脚本
├── LPMFCNet_test_color.py  # 彩色输出测试脚本
├── LPMFCNet_test_saliency.py # 显著性测试脚本
├── data.py                 # 数据加载和预处理
├── data_aug.m              # MATLAB数据增强脚本
├── utils.py                # 工具函数
└── requirements.txt        # 依赖列表
```

## 环境要求
- Python 3.x
- PyTorch
- torchvision
- numpy
- Pillow (PIL)
- opencv-python
- matplotlib
- thop (用于计算模型参数量和计算量)
- pytorch_iou (IoU损失计算)
- scipy
- imageio
- tensorboard (用于训练可视化)

## 安装依赖
```bash
pip install -r requirements.txt
```

## 数据集准备
1. 下载数据集（如ORSSD、EORSSD等）
2. 按照以下结构组织数据集：
   ```
   dataset/
   └── 数据集名称/
       ├── train/
       │   ├── image/  # 训练图像
       │   └── gt/      # 训练标签
       └── test/
           ├── image/   # 测试图像
           └── gt/      # 测试标签
   ```
3. 在训练和测试脚本中修改数据集路径，取消相应数据集路径的注释

## 训练模型
```bash
python LPMFCNet_train.py --epoch 50 --lr 1e-4 --batchsize 8 --trainsize 256
```

参数说明：
- `--epoch`: 训练轮数，默认50
- `--lr`: 学习率，默认1e-4
- `--batchsize`: 批处理大小，默认8
- `--trainsize`: 训练图像大小，默认256
- `--clip`: 梯度裁剪阈值，默认0.5
- `--decay_rate`: 学习率衰减率，默认0.1
- `--decay_epoch`: 学习率衰减轮数，默认30
- `--testsize`: 测试图像大小，默认256

## 测试模型
```bash
python LPMFCNet_test.py --testsize 256
```

测试结果将保存在`./results/MOB/数据集名称/`目录下。

参数说明：
- `--testsize`: 测试图像大小，默认256

## 可视化特征图
### 灰度特征图
```bash
python LPMFCNet_test_saliency.py --testsize 256
```

### 彩色特征图（使用Jet色彩映射）
```bash
python LPMFCNet_test_color.py --testsize 256
```

## 模型架构
LPMFCNet主要包含以下核心组件：
1. **骨干网络**：MobileNetV3-large，用于特征提取
2. **NonLocalBlock_R**：非局部注意力机制，用于捕获长距离依赖关系
3. **BRUModule**：双向残差上采样模块，用于特征恢复
4. **RFM (Redundancy Feature Module)**：冗余特征模块，用于多尺度特征融合
5. **预测解码器**：生成最终的显著性图

## 损失函数
模型使用组合损失函数进行训练：
- BCEWithLogitsLoss (二值交叉熵损失)
- IoU损失

## 评估指标
训练过程中会自动计算并记录以下指标：
- 损失值 (Loss)
- S-measure (Sm)：用于评估显著性图质量的结构相似性指标
- 运行时间
- 帧率 (FPS)

## 注意事项
1. 确保数据集路径设置正确，可在脚本中通过取消注释相应路径来切换数据集
2. 训练前请确保下载MobileNetV3预训练权重并放置在正确位置
3. 训练结果会自动保存到`models/LPMFCNet_MOB/`目录
4. 可以通过TensorBoard查看训练日志：`tensorboard --logdir=LPMFCNet-logs`
5. GPU使用可以在脚本中通过`torch.cuda.set_device()`设置

## 引用
如果您在研究中使用了此项目，请考虑引用相关工作。
