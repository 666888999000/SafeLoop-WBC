# SafeLoop-WBC: Safety-Gated Minimal Recursive Self-Improvement Closed-Loop System for Embodied Whole-Body Control

本仓库为深圳大学 2026 级人工智能专业《深度学习》课程期末大作业论文《**递归自我改进综述及基于安全门控的具身全身控制最小闭环系统研究**》的配套可复现代码实现。项目围绕**具身智能全身控制（Whole-Body Control, WBC）**构建了一个具备自主验证、结构化归因、双闭环协同演化与防退化安全门控机制的最小递归自我改进（Minimal RSI）闭环系统 **SafeLoop-WBC**。

## 1. 系统架构与核心机制

**SafeLoop-WBC** 针对 5 自由度（5-DOF）平面人形机器人全身控制任务（同时满足动态末端轨迹跟踪、质心与 ZMP 稳定裕度约束、躯干直立与力矩/摩擦锥物理约束，且面临未知负载质量、未建模关节阻尼及躯干外推冲击扰动），实现了参数层与控制框架（Harness）层的双闭环协同自我改进：

1. **优化对象 $\mathcal{S}_k = (\mathcal{H}_k, \theta_k, \mathcal{M}_k)$**：
   - **控制框架 $\mathcal{H}_k$（12 维）**：逆动力学 QP-WBC 任务优先级权重、任务空间 PD 阻抗增益、以及基于捕获点（DCM, Divergent Component of Motion）的动态控制屏障重加权律参数。
   - **残差策略参数 $\theta_k$**：轻量级 PyTorch 神经网络 $\pi_\theta(s)$（`16 → 64 → 64 → 5`），输出有界关节加速度残差以补偿未建模动力学偏差。
   - **元适应状态 $\mathcal{M}_k$**：在线更新的 $12 \times 5$ 诊断敏感度矩阵与自适应变异步长 $\sigma_k$。
2. **自主验证与结构化反馈 $\mathcal{V}$**：
   - 多场景物理压力验证集（标称跟踪、外推恢复、未知负载、复合扰动）+ 独立分布外（OOD）泛化验证集。
   - 输出硬安全不变量（跌倒率、ZMP 越界率、摩擦锥越界率、力矩饱和率）与 5 维结构化失效诊断向量 $\mathbf{d}_k = [d_{\text{track}}, d_{\text{zmp}}, d_{\text{torque}}, d_{\text{chatter}}, d_{\text{posture}}]$。
3. **迭代策略**：
   - **外层诊断驱动 Harness 演化**：结合诊断向量与元敏感度矩阵生成定向变异提案，并在每代根据真实物理反馈在线更新 $\mathcal{M}_k$。
   - **内层零人工标注残差自蒸馏**：从本体状态遥测中计算实际加速度与标称指令的动力学偏差，通过优势加权回归（AWR）自蒸馏更新 $\theta_k$。
   - **防退化安全门控（Safety Gate）与自主课程升级（L1 → L3）**：仅当候选体在安全不变量不退化且综合适应度严格提升时才提交至精英档案库，否则自动回滚并收缩搜索步长；当前难度达标后自动提升外推冲量与负载不确定度。

## 2. 目录结构

```text
SafeLoop-WBC/
├── README.md                   # 项目说明与复现指南
├── requirements.txt            # Python 依赖列表
├── run_experiments.py          # 多随机种子全量对比、消融与 Reward-Hacking 实验入口
├── plot_results.py             # 生成 300-DPI 论文插图脚本
├── src/
│   ├── __init__.py
│   ├── robot_dynamics.py       # 5-DOF 平面人形机器人精确欧拉-拉格朗日刚体动力学
│   ├── wbc_controller.py       # DCM 控制屏障 QP-WBC 控制器、Harness 参数化与 PyTorch 残差网络
│   ├── verifier.py             # 自主物理验证器、5 维失效诊断与本体遥测自蒸馏样本提取
│   └── rsi_engine.py           # 双闭环协同 RSI 引擎（归因/自蒸馏/安全门控/自主课程）
└── results/
    ├── experiment_results.json # 全量实验原始日志（含每代指标、消融与轨迹）
    ├── best_rsi_wbc.pt         # 最优 SafeLoop-WBC 残差策略权重与 Harness 配置
    └── figures/                # 自动生成的 5 张 300-DPI 论文插图
```

## 3. 环境配置与一键复现

```bash
git clone https://github.com/666888999000/SafeLoop-WBC.git
cd SafeLoop-WBC
pip install -r requirements.txt

# 1. 运行全量 3 种子对比与消融实验（纯 CPU 可运行）
python run_experiments.py --seeds 42 101 2026 --generations 12

# 2. 生成全部 5 张高清论文插图至 results/figures/
python plot_results.py
```

## 4. 实验模式与核心结果（3 组随机种子：42, 101, 2026）

| 方法配置 | Canonical 适应度 (↑) | 末端 RMSE (cm ↓) | ZMP 越界率 (% ↓) | 力矩抖振 (N·m/s) | 最优 OOD 得分 (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 静态基线 QP-WBC (Gen 0) | 8.52 ± 0.14 | 10.10 ± 0.00 | 8.46 ± 0.05 | 157.6 ± 0.1 | −31.76 |
| Param-Only RSI（仅残差自蒸馏） | 17.69 ± 0.79 | 8.43 ± 0.13 | 8.50 ± 0.00 | 150.6 ± 1.2 | −7.14 |
| Ungated Random（无诊断无安全门控） | 39.17 ± 2.51 | 7.37 ± 2.63 | 2.42 ± 1.76 | 176.4 ± 34.9 | 33.50 |
| Harness-Only RSI（仅控制框架演化） | 48.04 ± 2.02 | 6.96 ± 0.68 | 1.04 ± 1.47 | 147.0 ± 23.0 | 9.13 |
| **SafeLoop-WBC（双闭环协同，本文）** | **51.63 ± 3.69** | **6.89 ± 0.66** | **0.00 ± 0.00** | **183.9 ± 27.8** | **24.92** |
| Reward-Hacking（代理 / 真实审计） | 61.02 / 20.01* | 4.70 ± 1.03 | 8.75 ± 1.58 | 199.8 ± 21.2 | −8.26* |
