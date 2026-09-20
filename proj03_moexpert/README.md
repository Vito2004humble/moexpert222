# proj03: MoExpert — Mixture-of-Experts Gait + Impedance Control

**Target venue:** IROS 2026 / IEEE RA-L / Mechatronics

---

## 这是什么

MoExpert: 一个混合专家（MoE）框架，同时解决步态识别和平滑阻抗控制。核心思路是 sparse Top-2 gating 的权重兼作阻抗参数的插值系数，在步态模式切换时产生平滑的刚度/阻尼轨迹，消除硬切换带来的扭矩不连续。

- 架构：共享CNN骨干 + 6个专家MLP + 稀疏门控网络
- 88.4K 参数，1.33ms GPU 推理延迟
- 训练目标：分类损失 + 负载均衡损失 + 多样性损失

## 当前状态

| 项目 | 状态 |
|------|------|
| 代码 | ✅ 模型实现完整（`src/models/moexpert.py`），4个实验脚本 |
| 论文 | ✅ `paper/me/me.tex`（IEEE 格式，完整稿） |
| 数据 | ❌ `data/processed/har.npz` 不存在，需要自行生成 |
| 结果 | ❌ 无结果文件（论文中的数据来自之前运行，未保存） |

### 论文报告的结果（HAR 数据集，5-fold CV）

| 指标 | 值 |
|------|-----|
| Accuracy | 77.0% |
| Macro F1 | 0.782 |
| AUC | 0.944 |
| 参数量 | 88.4K |
| GPU 延迟 | 1.33ms |
| 过渡能量降低 | 63.8%（vs 硬切换） |

## 如何使用

### 1. 安装依赖
```bash
pip install torch numpy scikit-learn pyyaml matplotlib
```

### 2. 准备数据
```bash
# 需要手动下载 UCI HAR 数据集并处理为 npz 格式
# 期望路径: data/processed/har.npz
# 内容: windows(N,6,128), labels(N,), subjects(N,)
# 6通道 = acc_xyz + gyro_xyz, 50Hz, 128采样点=2.56秒窗口
```

### 3. 运行实验
```bash
python scripts/exp1_main_classification.py   # 主分类实验（5-fold CV）
python scripts/exp2_gate_analysis.py         # 门控权重可视化分析
python scripts/exp3_impedance_simulation.py  # 阻抗控制器仿真
python scripts/exp4_baselines.py             # 基线方法对比
```

## 文件结构
```
├── configs/
│   ├── default.yaml            # 模型和训练配置
│   ├── label_mapping.json      # 统一6类标签映射
│   └── splits.json             # 交叉验证划分定义
├── src/
│   ├── models/
│   │   ├── moexpert.py         # MoExpert 模型（核心）
│   │   ├── baselines.py        # SVM/RF/CNN/BiLSTM 基线
│   │   └── impedance_controller.py  # 阻抗控制器仿真
│   ├── data/                   # 数据加载、标签映射、窗口化
│   ├── train/                  # 训练循环和损失函数
│   ├── eval/                   # 评估指标和可视化
│   └── utils/                  # 工具函数
├── scripts/
│   ├── exp1_main_classification.py
│   ├── exp2_gate_analysis.py
│   ├── exp3_impedance_simulation.py
│   └── exp4_baselines.py
├── paper/me/
│   ├── me.tex                  # LaTeX 论文
│   ├── me.bib                  # 参考文献
│   ├── fig*.pdf                # 12张论文图表
│   └── ieeeconf.cls            # IEEE 格式文件
```

## 投稿还需要做什么

### 必须完成
1. **生成数据文件**：`data/processed/har.npz` 不存在，需编写预处理脚本下载 UCI HAR 并转换
2. **重跑所有实验**：论文中的结果无法验证（无结果文件），必须从头重跑并保存
3. **验证论文数值**：重跑后核对论文中所有表格数值是否与实际结果一致
4. **补阻抗仿真结果**：63.8% 过渡能量降低的声明需要有可复现的仿真日志支撑

### 建议改进
5. **增加数据集**：论文已精简为仅 HAR 一个数据集，补 REALDISP 或 PAMAP2 会更有说服力
6. **实际硬件验证**：论文 Limitation 部分承认只做了离线仿真，如有条件补硬件实验
7. **与更多 MoE 变体对比**：目前对比了 DenseMoE 和 SwitchTop1，可补 Hash routing 等
8. **可解释性分析**：专家特化模式（Table specialization）需要更深入的可视化分析

### 关键风险
- ⚠️ **无数据无结果**：当前包里没有数据文件也没有结果文件，论文中的所有数值来自「之前某次运行」但未被保存。重跑后数值可能不同。
- ⚠️ **阻抗控制部分是仿真**：并非真实外骨骼实验，需在投稿时注意不要过度声称。

### 适合的投稿目标
| 类型 | 目标 | 说明 |
|------|------|------|
| 会议 | IROS workshop, pedestrian locomotion workshop, IEEE EMBC | 当前适合 |
| 期刊 | IEEE RA-L (letter), Mechatronics, Sensors | 补数据和硬件后适合 |

**难度评估**：思路有新颖性（MoE gating → 阻抗插值），但缺乏可验证的结果是最大短板。需先重跑实验确认数值再投稿。
