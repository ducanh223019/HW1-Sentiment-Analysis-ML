"""Trực quan hóa kết quả tuning, overfitting, xếp hạng Test, phân rã miền, phân tích lỗi & ROC/PR Curves.

Sinh viên thực hiện: Lê Nguyễn Đức Anh — MSSV: 2451060001.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .eda import PALETTE_FEAT, PALETTE_SENT, PALETTE_SRC
from .modeling import DUMMY_NAME, FEATURES, MODEL_GROUPS, get_model_scope

PALETTE_GROUP: dict[str, str] = {
    "Single ML": "#264653",
    "Ensemble Learning": "#E76F51",
    "Baseline": "#9AA6AF",
}


def _configure_plot_style() -> None:
    """Thiết lập cấu hình đồ họa thống nhất với các biểu đồ EDA."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 160,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.framealpha": 0.92,
    })


def _save_fig(fig: plt.Figure, out_path: Path, show: bool = False) -> Path:
    """Lưu biểu đồ PNG sạch sẽ và giải phóng bộ nhớ."""
    fig.savefig(out_path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return out_path


def _algo_label(name: str) -> str:
    """Gắn nhãn ngắn [Mở rộng] cho 5 thuật toán ngoài Lab03 Core."""
    if name == DUMMY_NAME:
        return name
    return f"{name} [MR]" if get_model_scope(name) == "Mở rộng" else name


def plot_tuning_default_vs_tuned(
    selected_df: pd.DataFrame,
    figures_dir: str | Path,
    show: bool = False,
) -> Path:
    """Hình 7: So sánh Validation F1 giữa tham số mặc định và sau tuning (14 thuật toán)."""
    _configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 8.2), sharey=True)
    algo_order = list(MODEL_GROUPS.keys())
    y_labels = [_algo_label(a) for a in algo_order]

    for ax, feat in zip(axes, FEATURES):
        sub = (
            selected_df[selected_df["Feature"] == feat]
            .set_index("Algorithm")
            .reindex(algo_order)
        )
        y_pos = np.arange(len(algo_order))
        height = 0.36

        ax.barh(
            y_pos - height / 2,
            sub["Default_Val_F1"],
            height=height,
            color="#9AA6AF",
            edgecolor="black",
            linewidth=0.45,
            label="Mặc định (Candidate_ID=0)",
        )
        ax.barh(
            y_pos + height / 2,
            sub["Val_F1"],
            height=height,
            color=PALETTE_FEAT[feat],
            edgecolor="black",
            linewidth=0.45,
            label=f"Sau tuning ({feat})",
        )

        # Đường ngăn giữa Single ML (7) và Ensemble Learning (7)
        ax.axhline(6.5, color="#4B5563", linestyle=":", linewidth=1.1, alpha=0.75)

        for idx, row in enumerate(sub.itertuples(index=False)):
            ax.text(
                float(row.Default_Val_F1) + 0.004,
                idx - height / 2,
                f"{row.Default_Val_F1:.4f}",
                va="center",
                fontsize=7.8,
                color="#374151",
            )
            delta = float(row.Delta_Default_F1)
            suffix = f" (+{delta:.4f})" if delta > 1e-6 else " (=)"
            ax.text(
                float(row.Val_F1) + 0.004,
                idx + height / 2,
                f"{row.Val_F1:.4f}{suffix}",
                va="center",
                fontsize=7.8,
                fontweight="bold" if delta > 1e-6 else "normal",
                color="#111827",
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_labels, fontsize=9.2)
        ax.invert_yaxis()
        ax.set_xlim(0.50, 0.98)
        ax.set_xlabel("Validation F1-score")
        ax.set_title(f"Biểu diễn {feat}: Mặc định vs Sau tuning")
        ax.legend(loc="lower right", fontsize=8.6)
        ax.grid(axis="x", linestyle="--", alpha=0.5)

    fig.suptitle(
        "Hình 7. So sánh Validation F1: Cấu hình mặc định vs Tuned trên 14 thuật toán (9 Lab03 Core + 5 [MR] Mở rộng)",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, Path(figures_dir) / "fig07_tuning_default_vs_tuned.png", show=show)


def plot_decision_tree_overfitting(
    depth_df: pd.DataFrame,
    figures_dir: str | Path,
    show: bool = False,
) -> Path:
    """Hình 8: Đường cong phức tạp Train F1 vs Validation F1 của Decision Tree theo max_depth."""
    _configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), sharey=True)
    depth_order = ["5", "10", "20", "40", "None"]

    for ax, feat in zip(axes, FEATURES):
        sub = depth_df[depth_df["Feature"] == feat].copy()
        sub["Max_Depth"] = sub["Max_Depth"].astype(str)
        sub = sub.set_index("Max_Depth").reindex(depth_order)

        x = np.arange(len(depth_order))
        tr_vals = sub["Train_F1"].to_numpy(dtype=float)
        va_vals = sub["Val_F1"].to_numpy(dtype=float)

        ax.plot(x, tr_vals, marker="o", linewidth=2.3, color="#E76F51", label="Train F1")
        ax.plot(x, va_vals, marker="s", linewidth=2.3, color=PALETTE_FEAT["TF-IDF"], label="Validation F1")
        ax.fill_between(x, va_vals, tr_vals, color="#E76F51", alpha=0.12, label="Khoảng quá khớp (Gap)")

        for xi, tv, vv in zip(x, tr_vals, va_vals):
            ax.annotate(f"{tv:.3f}", (xi, tv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#B45309")
            ax.annotate(f"{vv:.3f}", (xi, vv), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#1F2937")

        best_idx = int(np.argmax(va_vals))
        ax.scatter([best_idx], [va_vals[best_idx]], s=110, facecolors="none", edgecolors="#111827", linewidths=1.8, zorder=5)

        ax.set_xticks(x)
        ax.set_xticklabels(depth_order)
        ax.set_xlabel("max_depth (độ sâu tối đa của cây)")
        ax.set_ylim(0.40, 1.07)
        ax.set_title(f"Decision Tree ({feat}) — Quá khớp theo độ sâu")
        ax.legend(loc="lower right")
        ax.grid(True, linestyle="--", alpha=0.5)

    axes[0].set_ylabel("F1-score")
    fig.suptitle(
        "Hình 8. Chẩn đoán quá khớp (Train F1 vs Validation F1) của Decision Tree theo max_depth",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, Path(figures_dir) / "fig08_decision_tree_overfitting.png", show=show)


def plot_test_model_ranking(
    final_test_df: pd.DataFrame,
    figures_dir: str | Path,
    show: bool = False,
) -> Path:
    """Hình 9: Xếp hạng Test F1 của 28 cấu hình tuned + Dummy baseline kèm 95% Bootstrap CI."""
    _configure_plot_style()
    df_plot = final_test_df.sort_values("Rank", ascending=True).reset_index(drop=True)
    labels = [
        f"#{row.Rank} {_algo_label(row.Algorithm)} ({row.Feature})"
        for row in df_plot.itertuples(index=False)
    ]
    colors = [
        "#9AA6AF" if row.Algorithm == DUMMY_NAME else PALETTE_FEAT[row.Feature]
        for row in df_plot.itertuples(index=False)
    ]

    f1_vals = df_plot["F1"].to_numpy(dtype=float)
    err_low = np.clip(f1_vals - df_plot["F1_CI_low"].to_numpy(dtype=float), 0.0, None)
    err_high = np.clip(df_plot["F1_CI_high"].to_numpy(dtype=float) - f1_vals, 0.0, None)

    fig, ax = plt.subplots(figsize=(13.5, 11.8))
    y_pos = np.arange(len(df_plot))
    ax.barh(
        y_pos,
        f1_vals,
        xerr=[err_low, err_high],
        color=colors,
        edgecolor="black",
        linewidth=0.4,
        capsize=2.6,
        error_kw={"elinewidth": 1.0, "ecolor": "#374151"},
        alpha=0.92,
    )

    dummy_rows = df_plot[df_plot["Algorithm"] == DUMMY_NAME]
    if not dummy_rows.empty:
        dummy_f1 = float(dummy_rows["F1"].iloc[0])
        ax.axvline(dummy_f1, color="#6B7280", linestyle="--", linewidth=1.3)

    for idx, row in enumerate(df_plot.itertuples(index=False)):
        text_x = float(row.F1_CI_high) + 0.007
        ax.text(
            text_x,
            idx,
            f"{row.F1:.4f} [{row.F1_CI_low:.3f}, {row.F1_CI_high:.3f}]",
            va="center",
            fontsize=7.9,
            color="#111827",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 1.05)
    ax.set_xlabel("Held-out Test F1-score (với khoảng tin cậy 95% Bootstrap)")
    ax.set_title("Hình 9. Bảng xếp hạng Test F1-score của 28 cấu hình Refit (85%) và Dummy Baseline")

    legend_handles = [
        Patch(facecolor=PALETTE_FEAT["TF-IDF"], edgecolor="black", label="TF-IDF (Tuned + Refit)"),
        Patch(facecolor=PALETTE_FEAT["BoW"], edgecolor="black", label="BoW (Tuned + Refit)"),
        Patch(facecolor="#9AA6AF", edgecolor="black", label="Dummy Baseline (most_frequent)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    fig.tight_layout()
    return _save_fig(fig, Path(figures_dir) / "fig09_test_model_ranking.png", show=show)


def plot_test_bow_vs_tfidf(
    final_test_df: pd.DataFrame,
    figures_dir: str | Path,
    show: bool = False,
) -> Path:
    """Hình 10: So sánh trực tiếp BoW vs TF-IDF trên 14 thuật toán tại tập Test."""
    _configure_plot_style()
    tuned = final_test_df[final_test_df["Algorithm"] != DUMMY_NAME].copy()
    piv = tuned.pivot(index="Algorithm", columns="Feature", values="F1")
    piv["Max_F1"] = piv[["BoW", "TF-IDF"]].max(axis=1)
    piv["Delta_TFIDF_minus_BoW"] = piv["TF-IDF"] - piv["BoW"]
    piv = piv.sort_values("Max_F1", ascending=False)
    disp_labels = [_algo_label(a) for a in piv.index]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(piv))
    width = 0.37
    b1 = axes[0].bar(
        x - width / 2,
        piv["BoW"],
        width=width,
        color=PALETTE_FEAT["BoW"],
        edgecolor="black",
        linewidth=0.4,
        label="BoW (CountVectorizer)",
    )
    b2 = axes[0].bar(
        x + width / 2,
        piv["TF-IDF"],
        width=width,
        color=PALETTE_FEAT["TF-IDF"],
        edgecolor="black",
        linewidth=0.4,
        label="TF-IDF (TfidfVectorizer)",
    )
    axes[0].bar_label(b1, fmt="%.3f", padding=2, fontsize=7.2, rotation=90)
    axes[0].bar_label(b2, fmt="%.3f", padding=2, fontsize=7.2, rotation=90)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(disp_labels, rotation=32, ha="right", fontsize=8.8)
    axes[0].set_ylim(0.55, 0.97)
    axes[0].set_ylabel("Test F1-score")
    axes[0].set_title("A. So sánh Test F1 theo từng thuật toán (vectorizer đồng nhất)")
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    deltas = piv["Delta_TFIDF_minus_BoW"]
    delta_colors = [PALETTE_FEAT["TF-IDF"] if d >= 0 else PALETTE_FEAT["BoW"] for d in deltas]
    y_pos = np.arange(len(piv))
    axes[1].barh(y_pos, deltas, color=delta_colors, edgecolor="black", linewidth=0.4, alpha=0.9)
    axes[1].axvline(0.0, color="#111827", linewidth=1.1)
    mean_delta = float(deltas.mean())
    axes[1].axvline(
        mean_delta,
        color="#264653",
        linestyle="--",
        linewidth=1.4,
        label=f"Trung bình = {mean_delta:+.4f}",
    )
    for idx, d in enumerate(deltas):
        offset = 0.002 if d >= 0 else -0.002
        ha = "left" if d >= 0 else "right"
        axes[1].text(d + offset, idx, f"{d:+.4f}", va="center", ha=ha, fontsize=8.0, fontweight="bold")

    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(disp_labels, fontsize=8.8)
    axes[1].invert_yaxis()
    max_abs = max(0.03, float(deltas.abs().max()) + 0.025)
    axes[1].set_xlim(-max_abs, max_abs)
    axes[1].set_xlabel("Chênh lệch Test F1 (TF-IDF − BoW)")
    axes[1].set_title("B. Độ chênh lệch ghép cặp (Dương = TF-IDF vượt trội)")
    axes[1].legend(loc="lower right")
    axes[1].grid(axis="x", linestyle="--", alpha=0.5)

    fig.suptitle(
        "Hình 10. Đánh giá công bằng hai cách biểu diễn BoW vs TF-IDF trên 14 thuật toán (Tập Test)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, Path(figures_dir) / "fig10_test_bow_vs_tfidf.png", show=show)


def plot_test_confusion_matrices(
    final_test_df: pd.DataFrame,
    figures_dir: str | Path,
    show: bool = False,
) -> Path:
    """Hình 11: Lưới 3x4 hiển thị Confusion Matrix của Top 11 cấu hình + Dummy baseline."""
    _configure_plot_style()
    ordered = final_test_df.sort_values("Rank", ascending=True).reset_index(drop=True)
    tuned_top = ordered[ordered["Algorithm"] != DUMMY_NAME].head(11)
    dummy_row = ordered[ordered["Algorithm"] == DUMMY_NAME].head(1)
    selected = pd.concat([tuned_top, dummy_row], ignore_index=True)

    fig, axes = plt.subplots(3, 4, figsize=(15.0, 10.2))
    vmax = int(selected[["TN", "FP", "FN", "TP"]].to_numpy().max())

    for ax, row in zip(axes.flat, selected.itertuples(index=False)):
        cm = np.array([[row.TN, row.FP], [row.FN, row.TP]], dtype=int)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Neg", "Pos"])
        disp.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
            values_format="d",
            im_kw={"vmin": 0, "vmax": vmax},
        )
        ax.set_title(
            f"#{row.Rank} {_algo_label(row.Algorithm)} ({row.Feature})\nF1={row.F1:.4f} | Acc={row.Accuracy:.4f}",
            fontsize=9.2,
            fontweight="bold",
        )
        ax.grid(False)

    for ax in list(axes.flat)[len(selected):]:
        ax.set_visible(False)

    fig.suptitle(
        "Hình 11. Ma trận nhầm lẫn trên tập Test — Top 11 cấu hình dẫn đầu và Dummy Baseline",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, Path(figures_dir) / "fig11_test_confusion_matrices.png", show=show)


def plot_refit_and_time_tradeoff(
    final_test_df: pd.DataFrame,
    figures_dir: str | Path,
    show: bool = False,
) -> Path:
    """Hình 12: Tác động của Refit (Train 70% vs Train+Val 85%) và đánh đổi Thời gian vs Test F1."""
    _configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 9.2))

    tuned = final_test_df[final_test_df["Algorithm"] != DUMMY_NAME].copy()
    tuned["Label"] = tuned["Algorithm"].map(_algo_label) + " (" + tuned["Feature"] + ")"
    tuned_sorted = tuned.sort_values("Delta_Refit_F1", ascending=True).reset_index(drop=True)

    y_pos = np.arange(len(tuned_sorted))
    deltas = tuned_sorted["Delta_Refit_F1"].to_numpy(dtype=float)
    bar_colors = ["#2A9D8F" if d >= 0 else "#D64550" for d in deltas]

    axes[0].barh(y_pos, deltas, color=bar_colors, edgecolor="black", linewidth=0.4, alpha=0.9)
    axes[0].axvline(0.0, color="#111827", linewidth=1.1)
    mean_d = float(np.mean(deltas))
    axes[0].axvline(
        mean_d,
        color="#264653",
        linestyle="--",
        linewidth=1.4,
        label=f"Trung bình = {mean_d:+.4f}",
    )

    for idx, d in enumerate(deltas):
        off = 0.0011 if d >= 0 else -0.0011
        ha = "left" if d >= 0 else "right"
        axes[0].text(d + off, idx, f"{d:+.4f}", va="center", ha=ha, fontsize=7.6)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(tuned_sorted["Label"], fontsize=8.0)
    max_abs = max(0.025, float(np.max(np.abs(deltas))) + 0.015)
    axes[0].set_xlim(-max_abs, max_abs)
    axes[0].set_xlabel("Chênh lệch Test F1 (Refit 85% − Train 70%)")
    axes[0].set_title("A. Lợi ích khi Refit trên toàn bộ Train + Validation (85%)")
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="x", linestyle="--", alpha=0.5)

    df_time = final_test_df.copy()
    df_time["Total_Time_s"] = df_time["Train_Time_s"] + df_time["Infer_Time_s"]
    markers = {"Single ML": "o", "Ensemble Learning": "s", "Baseline": "^"}

    for grp in ["Single ML", "Ensemble Learning", "Baseline"]:
        sub = df_time[df_time["Group"] == grp]
        for feat in FEATURES:
            sub_f = sub[sub["Feature"] == feat]
            if sub_f.empty:
                continue
            color = "#9AA6AF" if grp == "Baseline" else PALETTE_FEAT[feat]
            axes[1].scatter(
                sub_f["Total_Time_s"],
                sub_f["F1"],
                s=90,
                marker=markers[grp],
                color=color,
                edgecolor="black",
                linewidth=0.65,
                alpha=0.92,
                label=f"{grp} — {feat}" if grp != "Baseline" else "Dummy Baseline",
            )

    highlight = pd.concat([
        df_time.nsmallest(4, "Rank"),
        df_time.nlargest(3, "Total_Time_s"),
        df_time[df_time["Algorithm"] == DUMMY_NAME],
    ]).drop_duplicates(subset=["Algorithm", "Feature"])

    for idx_h, (_, row) in enumerate(highlight.iterrows()):
        y_off = 5 if idx_h % 2 == 0 else -11
        axes[1].annotate(
            f"{_algo_label(row['Algorithm'])} ({row['Feature']})",
            (row["Total_Time_s"], row["F1"]),
            textcoords="offset points",
            xytext=(5, y_off),
            fontsize=7.9,
            color="#111827",
        )

    axes[1].set_xscale("log")
    axes[1].set_xlabel("Tổng thời gian Fit 85% + Dự đoán Test (giây, thang log)")
    axes[1].set_ylabel("Test F1-score")
    axes[1].set_ylim(0.58, 0.93)
    axes[1].set_title("B. Đánh đổi giữa Chi phí thời gian và Test F1-score")
    axes[1].legend(loc="lower left", fontsize=8.3)
    axes[1].grid(True, which="both", linestyle="--", alpha=0.45)

    fig.suptitle(
        "Hình 12. Đánh giá tác động của Refit 85% và Đánh đổi Thời gian – Hiệu năng trên tập Test",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, Path(figures_dir) / "fig12_refit_and_time_tradeoff.png", show=show)


def plot_domain_breakdown(
    final_test_df: pd.DataFrame,
    domain_df: pd.DataFrame,
    figures_dir: str | Path,
    show: bool = False,
) -> Path:
    """Hình 13: Hiệu năng theo từng miền Amazon, IMDb, Yelp trên tập Test (29 cấu hình)."""
    _configure_plot_style()
    ordered = final_test_df.sort_values("Rank", ascending=True).reset_index(drop=True)
    ordered["Config"] = (
        "#" + ordered["Rank"].astype(str) + " "
        + ordered["Algorithm"].map(_algo_label)
        + " (" + ordered["Feature"] + ")"
    )

    dom_piv = domain_df.pivot(index=["Algorithm", "Feature"], columns="Domain", values="F1").reset_index()
    merged = ordered.merge(dom_piv, on=["Algorithm", "Feature"], how="left")
    heat_df = merged.set_index("Config")[["Amazon", "IMDb", "Yelp", "F1"]].rename(columns={"F1": "Overall"})

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16.5, 11.4),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    sns.heatmap(
        heat_df,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.55,
        vmax=0.95,
        linewidths=0.5,
        annot_kws={"size": 7.8},
        ax=axes[0],
        cbar_kws={"label": "Test F1-score"},
    )
    axes[0].set_title("A. Ma trận Test F1 theo từng miền (29 cấu hình, xếp theo Rank)")
    axes[0].set_ylabel("")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="y", labelsize=8.1)

    top6_plus_dummy = pd.concat([
        ordered[ordered["Algorithm"] != DUMMY_NAME].head(6),
        ordered[ordered["Algorithm"] == DUMMY_NAME],
    ])
    sub_dom = domain_df.merge(
        top6_plus_dummy[["Algorithm", "Feature", "Rank"]],
        on=["Algorithm", "Feature"],
        how="inner",
    )
    sub_dom["Config"] = (
        "#" + sub_dom["Rank"].astype(str) + " "
        + sub_dom["Algorithm"].map(_algo_label)
        + " (" + sub_dom["Feature"] + ")"
    )
    cfg_order = top6_plus_dummy["Config"].tolist()
    piv_top = sub_dom.pivot(index="Config", columns="Domain", values="F1").reindex(cfg_order)

    y = np.arange(len(piv_top))
    h = 0.25
    for offset, dom in [(-h, "Amazon"), (0.0, "IMDb"), (h, "Yelp")]:
        bars = axes[1].barh(
            y + offset,
            piv_top[dom],
            height=h,
            color=PALETTE_SRC[dom],
            edgecolor="black",
            linewidth=0.4,
            label=dom,
        )
        axes[1].bar_label(bars, fmt="%.3f", padding=3, fontsize=7.8)

    axes[1].set_yticks(y)
    axes[1].set_yticklabels(piv_top.index, fontsize=8.8)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.45, 0.99)
    axes[1].set_xlabel("Test F1-score theo miền")
    axes[1].set_title("B. Chi tiết Top 6 cấu hình & Dummy trên Amazon / IMDb / Yelp")
    axes[1].legend(title="Miền dữ liệu", loc="lower right")
    axes[1].grid(axis="x", linestyle="--", alpha=0.5)

    fig.suptitle(
        "Hình 13. Phân tích hiệu năng mô hình theo miền dữ liệu (Amazon, IMDb, Yelp) trên tập Test",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, Path(figures_dir) / "fig13_domain_breakdown.png", show=show)


def plot_error_analysis_dashboard(
    final_test_df: pd.DataFrame,
    error_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_predictions: dict[tuple[str, str], np.ndarray],
    figures_dir: str | Path,
    show: bool = False,
) -> Path:
    """Hình 14: Dashboard phân tích lỗi theo miền, độ dài, đồng thuận BoW-TFIDF và Error Taxonomy."""
    _configure_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2))

    y_true = test_df["label"].astype(int).to_numpy()
    domains = test_df["source"].astype(str).to_numpy()
    word_lens = test_df["text"].astype(str).str.split().str.len().to_numpy()
    len_bins = pd.cut(
        word_lens,
        bins=[0, 5, 12, 20, 1000],
        labels=["1–5 từ", "6–12 từ", "13–20 từ", ">20 từ"],
    )

    tuned_ranked = final_test_df[final_test_df["Algorithm"] != DUMMY_NAME].sort_values("Rank")
    n_tuned = len(tuned_ranked)
    top4 = tuned_ranked.head(4)

    # A. Tỷ lệ lỗi (%) theo miền trên Top 4 cấu hình
    dom_err_rows: list[dict[str, Any]] = []
    for row in top4.itertuples(index=False):
        preds = test_predictions[(row.Algorithm, row.Feature)]
        cfg_lbl = f"#{row.Rank} {_algo_label(row.Algorithm)}\n({row.Feature})"
        for dom in ["Amazon", "IMDb", "Yelp"]:
            mask = domains == dom
            err_rate = float((preds[mask] != y_true[mask]).mean() * 100.0)
            dom_err_rows.append({"Config": cfg_lbl, "Domain": dom, "Error_Rate_Pct": err_rate})
    dom_err_df = pd.DataFrame(dom_err_rows)
    dom_piv = dom_err_df.pivot(index="Config", columns="Domain", values="Error_Rate_Pct").reindex(
        [f"#{r.Rank} {_algo_label(r.Algorithm)}\n({r.Feature})" for r in top4.itertuples(index=False)]
    )
    dom_piv.plot(
        kind="bar",
        ax=axes[0, 0],
        color=[PALETTE_SRC["Amazon"], PALETTE_SRC["IMDb"], PALETTE_SRC["Yelp"]],
        edgecolor="black",
        linewidth=0.45,
        width=0.72,
    )
    for container in axes[0, 0].containers:
        axes[0, 0].bar_label(container, fmt="%.1f%%", padding=2, fontsize=7.8)
    axes[0, 0].set_title("A. Tỷ lệ lỗi Test (%) theo miền trên Top 4 cấu hình")
    axes[0, 0].set_ylabel("Tỷ lệ lỗi (%)")
    axes[0, 0].set_xlabel("")
    axes[0, 0].set_ylim(0, max(25.0, float(dom_piv.to_numpy().max()) + 5.0))
    axes[0, 0].tick_params(axis="x", rotation=0, labelsize=8.6)
    axes[0, 0].legend(title="Miền", loc="upper right", ncol=3)
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.5)

    # B. Tỷ lệ lỗi (%) theo nhóm độ dài câu
    bin_labels = ["1–5 từ", "6–12 từ", "13–20 từ", ">20 từ"]
    x_len = np.arange(len(bin_labels))
    for row in tuned_ranked.head(3).itertuples(index=False):
        preds = test_predictions[(row.Algorithm, row.Feature)]
        rates = [
            float((preds[len_bins == b] != y_true[len_bins == b]).mean() * 100.0)
            for b in bin_labels
        ]
        axes[0, 1].plot(
            x_len,
            rates,
            marker="o",
            linewidth=2.1,
            label=f"#{row.Rank} {_algo_label(row.Algorithm)} ({row.Feature})",
        )

    mean_rates: list[float] = []
    for b in bin_labels:
        mask = len_bins == b
        b_errs = [
            float((test_predictions[(r.Algorithm, r.Feature)][mask] != y_true[mask]).mean() * 100.0)
            for r in tuned_ranked.itertuples(index=False)
        ]
        mean_rates.append(float(np.mean(b_errs)))
    axes[0, 1].plot(
        x_len,
        mean_rates,
        marker="s",
        linestyle="--",
        linewidth=2.2,
        color="#111827",
        label=f"Trung bình {n_tuned} cấu hình tuned",
    )
    axes[0, 1].set_xticks(x_len)
    axes[0, 1].set_xticklabels([f"{b}\n(n={int((len_bins == b).sum())})" for b in bin_labels])
    axes[0, 1].set_ylabel("Tỷ lệ lỗi (%)")
    axes[0, 1].set_title("B. Tỷ lệ lỗi (%) theo độ dài câu trên tập Test")
    axes[0, 1].legend(loc="upper right", fontsize=8.2)
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)

    # C. Đồng thuận BoW vs TF-IDF trên Top 4 thuật toán hàng đầu
    top_algos = []
    for algo in tuned_ranked["Algorithm"]:
        if algo not in top_algos:
            top_algos.append(algo)
        if len(top_algos) == 4:
            break

    agree_rows: list[dict[str, Any]] = []
    for algo in top_algos:
        ok_bow = test_predictions[(algo, "BoW")] == y_true
        ok_tfidf = test_predictions[(algo, "TF-IDF")] == y_true
        agree_rows.append({
            "Algorithm": _algo_label(algo),
            "Cả 2 đúng": int(np.sum(ok_bow & ok_tfidf)),
            "Chỉ TF-IDF đúng": int(np.sum((~ok_bow) & ok_tfidf)),
            "Chỉ BoW đúng": int(np.sum(ok_bow & (~ok_tfidf))),
            "Cả 2 cùng sai": int(np.sum((~ok_bow) & (~ok_tfidf))),
        })
    agree_df = pd.DataFrame(agree_rows).set_index("Algorithm")
    agree_colors = ["#2A9D8F", "#52B788", "#E9C46A", "#D64550"]
    agree_df.plot(
        kind="barh",
        stacked=True,
        ax=axes[1, 0],
        color=agree_colors,
        edgecolor="black",
        linewidth=0.4,
    )
    for idx, algo in enumerate(agree_df.index):
        row_vals = agree_df.loc[algo]
        axes[1, 0].text(
            len(y_true) + 4,
            idx,
            f"TF-IDF+{int(row_vals['Chỉ TF-IDF đúng'])} / BoW+{int(row_vals['Chỉ BoW đúng'])} / Sai={int(row_vals['Cả 2 cùng sai'])}",
            va="center",
            fontsize=8.0,
            color="#111827",
        )
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_xlim(0, len(y_true) + 185)
    axes[1, 0].set_xlabel(f"Số mẫu tập Test (N={len(y_true)})")
    axes[1, 0].set_ylabel("")
    axes[1, 0].set_title("C. Mức độ đồng thuận BoW vs TF-IDF trên Top 4 thuật toán")
    axes[1, 0].legend(loc="lower right", fontsize=8.2)
    axes[1, 0].grid(axis="x", linestyle="--", alpha=0.5)

    # D. Phân bố Error Taxonomy (trên toàn bộ các mô hình tuned)
    tuned_err = error_df[error_df["Algorithm"] != DUMMY_NAME].copy()
    cat_ct = pd.crosstab(tuned_err["Error_Category"], tuned_err["Error_Kind"])
    for col in ["FP", "FN"]:
        if col not in cat_ct.columns:
            cat_ct[col] = 0
    cat_ct = cat_ct[["FP", "FN"]]
    cat_ct["Total"] = cat_ct["FP"] + cat_ct["FN"]
    cat_ct = cat_ct.sort_values("Total", ascending=True)

    cat_ct[["FP", "FN"]].plot(
        kind="barh",
        stacked=True,
        ax=axes[1, 1],
        color=[PALETTE_SENT["Negative"], "#457B9D"],
        edgecolor="black",
        linewidth=0.45,
    )
    total_all = int(cat_ct["Total"].sum())
    for idx, (_cat_name, row_v) in enumerate(cat_ct.iterrows()):
        pct = float(row_v["Total"]) / total_all * 100.0 if total_all > 0 else 0.0
        axes[1, 1].text(
            float(row_v["Total"]) + 15,
            idx,
            f"{int(row_v['Total'])} ({pct:.1f}%)",
            va="center",
            fontsize=8.4,
            color="#111827",
        )
    axes[1, 1].set_xlim(0, float(cat_ct["Total"].max()) * 1.25 if not cat_ct.empty else 10)
    axes[1, 1].set_xlabel(f"Tổng lượt dự đoán sai trên {n_tuned} cấu hình tuned")
    axes[1, 1].set_ylabel("")
    axes[1, 1].set_title("D. Phân loại nguyên nhân lỗi ngôn ngữ (FP vs FN)")
    axes[1, 1].legend(["FP (Neg -> Pos)", "FN (Pos -> Neg)"], loc="lower right")
    axes[1, 1].grid(axis="x", linestyle="--", alpha=0.5)

    fig.suptitle(
        f"Hình 14. Bảng điều khiển Phân tích lỗi đa mô hình trên tập Test ({n_tuned} cấu hình tuned)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, Path(figures_dir) / "fig14_error_analysis_dashboard.png", show=show)


def plot_roc_pr_curves(
    final_test_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_scores_map: dict[tuple[str, str], np.ndarray | None],
    figures_dir: str | Path,
    show: bool = False,
) -> Path:
    """Hình 15: ROC Curves & Precision-Recall Curves cho Top 3 BoW, Top 3 TF-IDF và Decision Tree."""
    _configure_plot_style()
    y_true = test_df["label"].astype(int).to_numpy()
    tuned = final_test_df[final_test_df["Algorithm"] != DUMMY_NAME].sort_values("Rank")

    selected_curves: list[tuple[str, str, str, str, float]] = []
    bow_styles = [("#D64550", "--", 2.3), ("#E07A5F", "--", 1.9), ("#F4A261", "-.", 1.7)]
    tf_styles = [("#1B7837", "-", 2.4), ("#2A9D8F", "-", 2.0), ("#457B9D", "-.", 1.8)]

    for feat, styles in [("BoW", bow_styles), ("TF-IDF", tf_styles)]:
        sub = tuned[tuned["Feature"] == feat]
        picked = 0
        for row in sub.itertuples(index=False):
            key = (row.Algorithm, row.Feature)
            sc = test_scores_map.get(key)
            if sc is None or not np.all(np.isfinite(sc)):
                continue
            col, ls, lw = styles[picked]
            selected_curves.append((row.Algorithm, row.Feature, col, ls, lw))
            picked += 1
            if picked == 3:
                break

    dt_key = ("Decision Tree", "TF-IDF")
    if dt_key in test_scores_map and test_scores_map[dt_key] is not None:
        if all((a, f) != dt_key for a, f, *_ in selected_curves):
            selected_curves.append(("Decision Tree", "TF-IDF", "#555555", ":", 1.6))

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.2))
    pos_rate = float(y_true.mean())

    for algo, feat, col, ls, lw in selected_curves:
        sc = np.asarray(test_scores_map[(algo, feat)], dtype=float)
        fpr, tpr, _ = roc_curve(y_true, sc)
        auc_val = roc_auc_score(y_true, sc)
        prec, rec, _ = precision_recall_curve(y_true, sc)
        ap_val = average_precision_score(y_true, sc)

        lbl_base = f"{_algo_label(algo)} ({feat})"
        axes[0].plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{lbl_base} | AUC={auc_val:.4f}")
        axes[1].plot(rec, prec, color=col, linestyle=ls, linewidth=lw, label=f"{lbl_base} | AP={ap_val:.4f}")

    axes[0].plot([0, 1], [0, 1], linestyle=":", color="#9AA6AF", linewidth=1.3, label="Ngẫu nhiên (AUC=0.5000)")
    axes[0].set_xlabel("False Positive Rate (FPR)")
    axes[0].set_ylabel("True Positive Rate (TPR)")
    axes[0].set_title("A. Đường cong ROC (Test Set)")
    axes[0].legend(loc="lower right", fontsize=8.0)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].axhline(pos_rate, linestyle=":", color="#9AA6AF", linewidth=1.3, label=f"Ngẫu nhiên (AP={pos_rate:.4f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_ylim(0.42, 1.03)
    axes[1].set_title("B. Đường cong Precision–Recall (Test Set)")
    axes[1].legend(loc="lower left", fontsize=8.0)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    fig.suptitle(
        "Hình 15. Đường cong ROC và Precision–Recall của Top mô hình BoW vs TF-IDF (có điểm liên tục)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, Path(figures_dir) / "fig15_roc_pr_curves.png", show=show)


def generate_all_modeling_figures(
    tuning_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    depth_df: pd.DataFrame,
    final_test_df: pd.DataFrame,
    domain_df: pd.DataFrame,
    error_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_predictions: dict[tuple[str, str], np.ndarray],
    figures_dir: str | Path,
    test_scores_map: dict[tuple[str, str], np.ndarray | None] | None = None,
    show: bool = False,
) -> list[Path]:
    """Sinh đầy đủ 9 biểu đồ fig07..fig15."""
    _ = tuning_df
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_tuning_default_vs_tuned(selected_df, fig_dir, show=show),
        plot_decision_tree_overfitting(depth_df, fig_dir, show=show),
        plot_test_model_ranking(final_test_df, fig_dir, show=show),
        plot_test_bow_vs_tfidf(final_test_df, fig_dir, show=show),
        plot_test_confusion_matrices(final_test_df, fig_dir, show=show),
        plot_refit_and_time_tradeoff(final_test_df, fig_dir, show=show),
        plot_domain_breakdown(final_test_df, domain_df, fig_dir, show=show),
        plot_error_analysis_dashboard(
            final_test_df,
            error_df,
            test_df,
            test_predictions,
            fig_dir,
            show=show,
        ),
    ]
    if test_scores_map is not None:
        paths.append(plot_roc_pr_curves(final_test_df, test_df, test_scores_map, fig_dir, show=show))
    return paths
