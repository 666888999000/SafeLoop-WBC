"""
Generate publication-quality 300-DPI figures for the RSI-WBC technical report.

Figures generated in results/figures/:
  fig1_architecture.png       : Dual-Loop Co-Evolutionary RSI-WBC Closed-Loop Architecture Diagram
  fig2_evolution_curves.png   : Canonical & OOD Fitness Evolution (Mean +/- Std across 3 seeds)
  fig3_ablation_metrics.png   : Multi-Metric Ablation & Reward-Hacking Comparison (Bar + Radar/Grouped)
  fig4_trajectory_compare.png : Before vs After RSI-WBC Physical Trajectory, ZMP Margin & DCM Barrier
  fig5_diagnostics_heatmap.png: Per-Generation 5-D Diagnostic Reduction & Curriculum Progression
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Configure clean Chinese + English academic typography
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

COLORS = {
    "full": "#1B4F72",           # Deep Navy
    "harness_only": "#D35400",   # Burnt Orange
    "param_only": "#1E8449",     # Forest Green
    "ungated_random": "#7D3C98", # Purple
    "reward_hacking": "#C0392B", # Crimson Red
    "baseline": "#5D6D7E",       # Slate Gray
}

LABELS_CN = {
    "full": "SafeLoop-WBC（双闭环协同，本文）",
    "harness_only": "Harness-Only RSI（仅控制框架演化）",
    "param_only": "Param-Only RSI（仅残差策略自蒸馏）",
    "ungated_random": "Ungated Random RSI（无诊断无安全门控）",
    "reward_hacking": "Reward-Hacking（缺失安全平滑约束）",
}


def plot_fig1_architecture(fig_dir: str):
    """Draw a clean, vector-crisp architecture diagram of the Dual-Loop RSI-WBC system."""
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec="#2C3E50", title_color="#1A252F"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            linewidth=1.5, edgecolor=ec, facecolor=fc, zorder=2
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top",
                fontsize=9.5, fontweight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + (h - 0.35) / 2, body, ha="center", va="center",
                fontsize=8.0, color="#2C3E50", linespacing=1.35, zorder=3)

    def arrow(x1, y1, x2, y2, label="", color="#34495E", rad=0.0, lpos=(0, 0)):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45",
                            color=color, lw=1.6, connectionstyle=f"arc3,rad={rad}"),
            zorder=4
        )
        if label:
            mx = (x1 + x2) / 2 + lpos[0]
            my = (y1 + y2) / 2 + lpos[1]
            ax.text(mx, my, label, fontsize=7.6, color=color, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=5)

    # Title banner
    ax.text(5.25, 5.38, "基于安全门控的具身全身控制最小 RSI 闭环系统（SafeLoop-WBC）架构",
            ha="center", va="center", fontsize=12.0, fontweight="bold", color="#1B4F72")

    # Background loop zones
    outer_zone = patches.FancyBboxPatch(
        (0.25, 2.70), 10.0, 2.35, boxstyle="round,pad=0.08,rounding_size=0.18",
        lw=1.2, ls="--", edgecolor="#2E86C1", facecolor="#EBF5FB", alpha=0.45, zorder=1
    )
    ax.add_patch(outer_zone)
    ax.text(0.45, 4.92, "外层闭环：Harness 演化 + 元敏感度学习 + 安全门控（慢时间尺度，按代迭代）",
            fontsize=8.2, fontweight="bold", color="#1B4F72", va="top")

    inner_zone = patches.FancyBboxPatch(
        (0.25, 0.25), 10.0, 2.20, boxstyle="round,pad=0.08,rounding_size=0.18",
        lw=1.2, ls="--", edgecolor="#1E8449", facecolor="#EAFAF1", alpha=0.45, zorder=1
    )
    ax.add_patch(inner_zone)
    ax.text(0.45, 2.32, "内层闭环：100 Hz QP-WBC 实时控制 + 物理验证器 + 残差策略自蒸馏（快时间尺度）",
            fontsize=8.2, fontweight="bold", color="#145A32", va="top")

    # Top row (Outer RSI Loop)
    draw_box(0.50, 2.95, 2.75, 1.65,
             "1. 诊断归因与元敏感度矩阵 M_k",
             "5维失效诊断向量 d_k\n(跟踪/ZMP/力矩/抖振/姿态)\n在线更新敏感度 M_k 与步长 σ_k\n生成定向 Harness 变异提案",
             "#D6EAF8", "#2E86C1")

    draw_box(3.85, 2.95, 2.80, 1.65,
             "2. 安全门控与精英档案库",
             "防退化安全门控 (Safety Gate):\n• 零跌倒增量 (ΔFall ≤ 0)\n• ZMP 越界不退化\n• 综合适应度严格提升\n通过则提交档案，否则回滚",
             "#FCF3CF", "#B7950B")

    draw_box(7.25, 2.95, 2.75, 1.65,
             "3. 自主课程升级器 (L1→L3)",
             "监测当前难度通过率与得分\n达标后自动提高外推冲量、\n未知负载质量与轨迹频率\n驱动能力持续外推",
             "#FADBD8", "#C0392B")

    # Bottom row (Inner Control & Self-Distillation Loop)
    draw_box(0.50, 0.62, 2.95, 1.48,
             "4. 控制框架 H_k + 残差策略 π_θ",
             "QP-WBC 逆动力学求解 (100 Hz)\n+ DCM 捕获点安全屏障动态重加权\n+ PyTorch 残差网络 $\\Delta\\ddot{q}_{res}(s)$\n(仅使用标称零负载内部模型)",
             "#D5F5E3", "#1E8449")

    draw_box(4.05, 0.62, 2.75, 1.48,
             "5. 5-DOF 刚体物理环境",
             "精确欧拉-拉格朗日动力学\n(200 Hz 半隐式欧拉积分)\n未知负载 + 躯干外推冲击\n+ 未建模关节阻尼 + ZMP/摩擦锥",
             "#E8DAEF", "#7D3C98")

    draw_box(7.35, 0.62, 2.65, 1.48,
             "6. 自主验证器与自蒸馏引擎",
             "多场景压力测试 + OOD 验证\n由本体遥测计算动力学偏差\n优势加权回归 (AWR) 更新 θ_k\n(零人工标注 / 零专家示教)",
             "#FDEBD0", "#CA6F1E")

    # Arrows
    arrow(3.25, 3.78, 3.85, 3.78, "候选 H'", "#1B4F72", lpos=(0, 0.22))
    arrow(6.65, 3.78, 7.25, 3.78, "已提交 S_k", "#B7950B", lpos=(0, 0.22))
    arrow(3.45, 1.36, 4.05, 1.36, "力矩 τ", "#1E8449", lpos=(0, 0.20))
    arrow(6.80, 1.36, 7.35, 1.36, "遥测轨迹", "#7D3C98", lpos=(0, 0.20))
    # Cross-loop arrows
    arrow(5.25, 2.95, 1.95, 2.10, "更新精英 H_k", "#1B4F72", rad=0.08, lpos=(-0.35, 0.08))
    arrow(8.65, 2.10, 1.95, 2.95, "诊断 d_k & 评估", "#CA6F1E", rad=-0.06, lpos=(0.35, 0.06))
    arrow(8.60, 2.95, 5.42, 2.10, "场景难度 L", "#C0392B", rad=-0.08, lpos=(0.45, 0.05))
    # Clean bottom return path for residual policy distillation (below Box 5)
    ax.plot([8.67, 8.67, 1.97, 1.97], [0.62, 0.36, 0.36, 0.62], color="#145A32", lw=1.6, zorder=4)
    ax.annotate("", xy=(1.97, 0.62), xytext=(1.97, 0.45),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", color="#145A32", lw=1.6), zorder=4)
    ax.text(5.35, 0.36, "自蒸馏更新参数 θ_k → θ_{k+1}（零人工示教）", fontsize=7.8, color="#145A32",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92), zorder=5)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig1_architecture.png"), bbox_inches="tight")
    plt.close()


def plot_fig2_evolution(data: dict, fig_dir: str):
    """Canonical & OOD fitness evolution curves (mean +/- std across seeds)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    modes = ["full", "harness_only", "param_only", "ungated_random"]

    for ax, metric, title, ylabel in [
        (axes[0], "canon_fitness", "(a) 标准压力测试集（Canonical）综合适应度演化", "综合适应度得分 (越高越好)"),
        (axes[1], "ood_fitness", "(b) 未见分布外测试集（OOD）泛化得分演化", "OOD 泛化适应度得分 (越高越好)"),
    ]:
        for mode in modes:
            runs = data["runs"][mode]
            gens = np.array([h["gen"] for h in runs[0]["history"]])
            vals = np.array([[h[metric] for h in r["history"]] for r in runs])
            mean = np.mean(vals, axis=0)
            std = np.std(vals, axis=0)
            lw = 2.4 if mode == "full" else 1.7
            ls = "-" if mode == "full" else ("--" if mode == "ungated_random" else "-.")
            marker = "o" if mode == "full" else None
            ax.plot(gens, mean, label=LABELS_CN[mode], color=COLORS[mode],
                    lw=lw, ls=ls, marker=marker, markersize=4.5)
            ax.fill_between(gens, mean - std, mean + std, color=COLORS[mode], alpha=0.14)

        # Baseline reference line
        base_val = np.mean([r["history"][0][metric] for r in data["runs"]["full"]])
        ax.axhline(base_val, color=COLORS["baseline"], ls=":", lw=1.3, label="初始静态 QP-WBC 基线 (Gen 0)")

        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("RSI 迭代代数 (Generation)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True,
               fontsize=8.3, bbox_to_anchor=(0.5, -0.06))
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(os.path.join(fig_dir, "fig2_evolution_curves.png"), bbox_inches="tight")
    plt.close()


def plot_fig3_ablation(data: dict, fig_dir: str):
    """Multi-metric ablation comparison + Reward-Hacking Goodhart's Law audit."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))

    groups = [
        ("baseline", "静态基线\nQP-WBC"),
        ("param_only", "Param-Only\nRSI"),
        ("harness_only", "Harness-Only\nRSI"),
        ("ungated_random", "Ungated\nRandom"),
        ("full", "SafeLoop-WBC\n(本文)"),
        ("reward_hacking", "Reward\nHacking"),
    ]

    def get_metric(key, metric):
        if key == "baseline":
            vals = [r["history"][0][metric] for r in data["runs"]["full"]]
        else:
            vals = [r["history"][-1][metric] for r in data["runs"][key]]
        return float(np.mean(vals)), float(np.std(vals))

    x = np.arange(len(groups))
    bar_colors = [COLORS[k] for k, _ in groups]
    xlabels = [lbl for _, lbl in groups]

    # Panel A: EE RMSE (cm) on Canonical
    means, stds = zip(*[get_metric(k, "canon_ee_rmse") for k, _ in groups])
    means = np.array(means) * 100.0
    stds = np.array(stds) * 100.0
    axes[0].bar(x, means, yerr=stds, color=bar_colors, alpha=0.88, capsize=3, width=0.62)
    axes[0].set_title("(a) 末端执行器跟踪误差 (cm ↓)", fontsize=9.8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(xlabels, fontsize=7.6)
    axes[0].grid(axis="y", ls="--", alpha=0.35)
    for i, m in enumerate(means):
        axes[0].text(i, m + stds[i] + 0.25, f"{m:.2f}", ha="center", va="bottom", fontsize=7.5)

    # Panel B: ZMP Violation Rate (%) on Canonical
    means, stds = zip(*[get_metric(k, "canon_zmp_viol") for k, _ in groups])
    means = np.array(means) * 100.0
    stds = np.array(stds) * 100.0
    axes[1].bar(x, means, yerr=stds, color=bar_colors, alpha=0.88, capsize=3, width=0.62)
    axes[1].set_title("(b) ZMP 稳定边界越界率 (% ↓)", fontsize=9.8, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(xlabels, fontsize=7.6)
    axes[1].grid(axis="y", ls="--", alpha=0.35)
    for i, m in enumerate(means):
        axes[1].text(i, m + stds[i] + 0.25, f"{m:.1f}%", ha="center", va="bottom", fontsize=7.5)

    # Panel C: OOD Generalization Fitness (higher is better)
    means, stds = zip(*[get_metric(k, "ood_fitness") for k, _ in groups])
    means = np.array(means)
    stds = np.array(stds)
    # For reward_hacking, plot its TRUE OOD fitness from audit if available
    if "reward_hacking_audit" in data:
        means[-1] = data["reward_hacking_audit"]["true_ood_fitness"]
        stds[-1] = 0.0
    axes[2].bar(x, means, yerr=stds, color=bar_colors, alpha=0.88, capsize=3, width=0.62)
    axes[2].axhline(0, color="#2C3E50", lw=0.9)
    axes[2].set_title("(c) OOD 真实综合泛化得分 (↑)", fontsize=9.8, fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(xlabels, fontsize=7.6)
    axes[2].grid(axis="y", ls="--", alpha=0.35)
    for i, m in enumerate(means):
        va = "bottom" if m >= 0 else "top"
        off = (stds[i] + 1.8) if m >= 0 else -(stds[i] + 1.8)
        axes[2].text(i, m + off, f"{m:.1f}", ha="center", va=va, fontsize=7.5)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig3_ablation_metrics.png"), bbox_inches="tight")
    plt.close()


def plot_fig4_trajectories(data: dict, fig_dir: str):
    """Before vs After Full RSI-WBC physical trajectories on combined_stress & OOD."""
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.4))

    tr_b = data["traces"]["before_stress"]["trace"]
    tr_a = data["traces"]["after_stress"]["trace"]
    t_b = np.array(tr_b["t"])
    t_a = np.array(tr_a["t"])

    ee_ref = np.array(tr_a["p_ee_ref"])
    ee_b = np.array(tr_b["p_ee"])
    ee_a = np.array(tr_a["p_ee"])

    # (a) 2D End-Effector Lissajous tracking under combined stress
    ax = axes[0, 0]
    ax.plot(ee_ref[:, 0], ee_ref[:, 1], "k--", lw=1.6, label="参考轨迹 (Reference)")
    ax.plot(ee_b[:, 0], ee_b[:, 1], color=COLORS["baseline"], lw=1.4, alpha=0.85, label="迭代前 (Gen 0 静态基线)")
    ax.plot(ee_a[:, 0], ee_a[:, 1], color=COLORS["full"], lw=1.8, label="迭代后 (SafeLoop-WBC)")
    ax.set_title("(a) 复合扰动下末端执行器 2D 轨迹跟踪", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("X 位置 (m)", fontsize=8.8)
    ax.set_ylabel("Z 高度 (m)", fontsize=8.8)
    ax.legend(fontsize=7.6, loc="best")
    ax.grid(True, ls="--", alpha=0.35)

    # (b) EE Tracking Error over time
    ax = axes[0, 1]
    err_b = np.linalg.norm(np.array(tr_b["p_ee_ref"]) - ee_b, axis=1) * 100.0
    err_a = np.linalg.norm(ee_ref - ee_a, axis=1) * 100.0
    ax.plot(t_b, err_b, color=COLORS["baseline"], lw=1.5, label="迭代前 (Gen 0)")
    ax.plot(t_a, err_a, color=COLORS["full"], lw=1.8, label="迭代后 (SafeLoop-WBC)")
    ax.axvspan(0.55, 0.75, color="#E74C3C", alpha=0.14, label="躯干外推冲击区间")
    ax.axvspan(1.35, 1.53, color="#E74C3C", alpha=0.14)
    ax.set_title("(b) 复合扰动下末端跟踪误差演化", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("时间 t (s)", fontsize=8.8)
    ax.set_ylabel("末端跟踪误差 (cm)", fontsize=8.8)
    ax.legend(fontsize=7.6, loc="upper right")
    ax.grid(True, ls="--", alpha=0.35)

    # (c) ZMP trajectory vs Foot Support Polygon on OOD Heavy Push
    tr_ob = data["traces"]["before_ood"]["trace"]
    tr_oa = data["traces"]["after_ood"]["trace"]
    ax = axes[1, 0]
    ax.plot(tr_ob["t"], tr_ob["p_zmp"], color=COLORS["baseline"], lw=1.4, alpha=0.85, label="迭代前 (Gen 0)")
    ax.plot(tr_oa["t"], tr_oa["p_zmp"], color=COLORS["full"], lw=1.8, label="迭代后 (SafeLoop-WBC)")
    ax.axhline(0.16, color="#C0392B", ls="--", lw=1.2, label="足底支撑多边形边界 [-0.10, +0.16] m")
    ax.axhline(-0.10, color="#C0392B", ls="--", lw=1.2)
    ax.fill_between([0, 2.0], -0.10, 0.16, color="#2ECC71", alpha=0.08)
    ax.set_ylim(-0.22, 0.28)
    ax.set_title("(c) OOD 强外推冲击下 ZMP 稳定裕度对比", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("时间 t (s)", fontsize=8.8)
    ax.set_ylabel("ZMP 水平位置 (m)", fontsize=8.8)
    ax.legend(fontsize=7.3, loc="lower right")
    ax.grid(True, ls="--", alpha=0.35)

    # (d) Torso Pitch Angle & DCM Barrier Boost on OOD Heavy Push
    ax = axes[1, 1]
    ax.plot(tr_ob["t"], np.rad2deg(tr_ob["theta_torso"]), color=COLORS["baseline"], lw=1.4, label="迭代前躯干倾角 (°)")
    ax.plot(tr_oa["t"], np.rad2deg(tr_oa["theta_torso"]), color=COLORS["full"], lw=1.8, label="迭代后躯干倾角 (°)")
    ax.set_title("(d) OOD 强外推冲击下躯干姿态稳定性对比", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("时间 t (s)", fontsize=8.8)
    ax.set_ylabel("躯干俯仰角 θ_torso (°)", fontsize=8.8)
    ax.axvspan(0.40, 0.60, color="#E74C3C", alpha=0.14, label="OOD 强冲击 (-46N / +48N)")
    ax.axvspan(1.15, 1.35, color="#E74C3C", alpha=0.14)
    ax.legend(fontsize=7.4, loc="best")
    ax.grid(True, ls="--", alpha=0.35)

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig4_trajectory_compare.png"), bbox_inches="tight")
    plt.close()


def plot_fig5_diagnostics(data: dict, fig_dir: str):
    """5-D Failure Diagnostic Evolution Heatmap + Curriculum & Commit Trace."""
    # Use seed 42 of Full RSI-WBC
    run = data["runs"]["full"][0]
    hist = run["history"]
    gens = [h["gen"] for h in hist]
    diags = np.array([h["canon_diagnostics"] for h in hist]).T  # shape (5, G)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Heatmap of 5-D diagnostics
    ax = axes[0]
    im = ax.imshow(diags, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=max(2.0, np.percentile(diags, 95)))
    ax.set_yticks(range(5))
    ax.set_yticklabels(["末端跟踪误差\n(d_track)", "ZMP 稳定裕度\n(d_zmp)",
                        "力矩饱和度\n(d_torque)", "高频力矩抖振\n(d_chatter)", "躯干姿态偏差\n(d_posture)"],
                       fontsize=8.3)
    ax.set_xticks(range(0, len(gens), 2))
    ax.set_xticklabels([str(gens[i]) for i in range(0, len(gens), 2)], fontsize=8.3)
    ax.set_xlabel("RSI 迭代代数 (Generation)", fontsize=9.2)
    ax.set_title("(a) 5维结构化失效诊断向量随迭代的衰减过程", fontsize=9.8, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("归一化诊断代价 (越低越好)", fontsize=8.2)

    # Commit type & curriculum progression
    ax = axes[1]
    canon_fit = [h["canon_fitness"] for h in hist]
    ood_fit = [h["ood_fitness"] for h in hist]
    curric = [h["curriculum_level"] for h in hist]
    ax.plot(gens, canon_fit, "-o", color=COLORS["full"], lw=1.9, markersize=4.5, label="Canonical 得分")
    ax.plot(gens, ood_fit, "-s", color=COLORS["param_only"], lw=1.7, markersize=4.0, label="OOD 泛化得分")

    # Mark rollback vs commit
    for h in hist[1:]:
        if not h["committed"]:
            ax.axvline(h["gen"], color="#BDC3C7", ls=":", lw=0.9, alpha=0.8)

    ax2 = ax.twinx()
    ax2.step(gens, curric, where="post", color="#D35400", ls="--", lw=1.5, label="课程难度等级 L")
    ax2.set_ylim(0.5, 3.6)
    ax2.set_yticks([1, 2, 3])
    ax2.set_yticklabels(["L1", "L2", "L3"], fontsize=8.3, color="#D35400")
    ax2.set_ylabel("自主课程难度等级", fontsize=8.8, color="#D35400")

    ax.set_title("(b) 单次运行适应度跃升与课程升级轨迹", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("RSI 迭代代数 (Generation)", fontsize=9.2)
    ax.set_ylabel("适应度得分", fontsize=9.2)
    ax.grid(True, ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=7.6)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig5_diagnostics_heatmap.png"), bbox_inches="tight")
    plt.close()


def main():
    res_dir = os.path.join(os.path.dirname(__file__), "results")
    fig_dir = os.path.join(res_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    with open(os.path.join(res_dir, "experiment_results.json"), "r", encoding="utf-8") as f:
        data = json.load(f)

    plot_fig1_architecture(fig_dir)
    plot_fig2_evolution(data, fig_dir)
    plot_fig3_ablation(data, fig_dir)
    plot_fig4_trajectories(data, fig_dir)
    plot_fig5_diagnostics(data, fig_dir)
    print(f"All 5 figures saved to {fig_dir}")


if __name__ == "__main__":
    main()
