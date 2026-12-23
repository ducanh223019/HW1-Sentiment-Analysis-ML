"""Khám phá dữ liệu (EDA) chỉ trên tập Train và thí nghiệm Preprocessing Ablation trên Validation.

Sinh viên thực hiện: Lê Nguyễn Đức Anh — MSSV: 2451060001.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from .data_prep import (
    PREP_MODES,
    RANDOM_STATE,
    SENTIMENT_SW,
    STANDARD_SW,
    normalize_base,
    preprocess_text,
)

PALETTE_FEAT: dict[str, str] = {"BoW": "#E07A5F", "TF-IDF": "#2A9D8F"}
PALETTE_SENT: dict[Any, str] = {
    0: "#D64550",
    1: "#2A9D8F",
    "Negative": "#D64550",
    "Positive": "#2A9D8F",
}
PALETTE_SRC: dict[str, str] = {"Amazon": "#457B9D", "IMDb": "#E9C46A", "Yelp": "#E76F51"}

NEGATION_REGEX = (
    r"\b(?:not|no|never|nor|neither|nothing|none|nobody|nowhere|"
    r"hardly|barely|scarcely|cannot|\w+n't)\b"
)


def _configure_plot_style() -> None:
    """Thiết lập style biểu đồ đồng nhất cho toàn bộ phần EDA và Ablation."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 160,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.framealpha": 0.9,
    })


def _basic_tokens(text: str) -> list[str]:
    """Tách token cơ bản giữ nguyên cấu trúc từ đơn và tỷ lệ đánh giá dạng 10/10."""
    return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+/\d+", str(text).lower())


def save_data_statistics(
    df_raw: pd.DataFrame,
    df_clean: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    results_dir: str | Path,
) -> pd.DataFrame:
    """Xuất bảng thống kê số lượng mẫu theo nhãn và miền ra results/data_statistics.csv."""
    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for split_name, part in [
        ("Raw", df_raw),
        ("Deduplicated", df_clean),
        ("Train", train_df),
        ("Validation", val_df),
        ("Test", test_df),
    ]:
        rows.append({
            "Split": split_name,
            "Total": int(len(part)),
            "Negative": int((part["label"] == 0).sum()),
            "Positive": int((part["label"] == 1).sum()),
            "Amazon": int((part["source"] == "Amazon").sum()),
            "IMDb": int((part["source"] == "IMDb").sum()),
            "Yelp": int((part["source"] == "Yelp").sum()),
        })

    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(res_path / "data_statistics.csv", index=False)
    return stats_df


def compute_log_odds(
    texts_pos: pd.Series | list[str],
    texts_neg: pd.Series | list[str],
    ngram_range: tuple[int, int] = (1, 1),
    min_df: int = 3,
    alpha: float = 1.0,
) -> pd.DataFrame:
    """Tính Weighted Log-Odds Ratio z-score (prior Dirichlet đều alpha=1.0)."""
    pos_list = list(texts_pos)
    neg_list = list(texts_neg)
    vec = CountVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b[a-z][a-z0-9_]+\b",
        ngram_range=ngram_range,
        min_df=min_df,
    )
    X_all = vec.fit_transform(pos_list + neg_list)
    n_pos = len(pos_list)
    c_pos = np.asarray(X_all[:n_pos].sum(axis=0)).ravel()
    c_neg = np.asarray(X_all[n_pos:].sum(axis=0)).ravel()
    vocab = np.array(vec.get_feature_names_out())

    total_pos = c_pos.sum()
    total_neg = c_neg.sum()
    vocab_n = len(vocab)

    p_pos = (c_pos + alpha) / (total_pos + alpha * vocab_n)
    p_neg = (c_neg + alpha) / (total_neg + alpha * vocab_n)
    log_odds = np.log(p_pos / (1.0 - p_pos)) - np.log(p_neg / (1.0 - p_neg))
    variance = 1.0 / (c_pos + alpha) + 1.0 / (c_neg + alpha)
    z_score = log_odds / np.sqrt(variance)

    return pd.DataFrame({
        "term": vocab,
        "pos_count": c_pos,
        "neg_count": c_neg,
        "total_count": c_pos + c_neg,
        "log_odds": log_odds,
        "z_score": z_score,
    }).sort_values("z_score", ascending=False).reset_index(drop=True)


def _plot_fig04_top_terms(
    eda_df: pd.DataFrame,
    fig_path: Path,
    show: bool = False,
) -> None:
    """Vẽ Hình 4: WordCloud nếu có thư viện wordcloud, ngược lại vẽ biểu đồ cột kép Matplotlib."""
    try:
        from wordcloud import WordCloud  # type: ignore

        keep_neg = {
            "not", "no", "nor", "never", "don't", "won't", "didn't",
            "isn't", "wasn't", "but", "very", "too",
        }
        wc_sw = STANDARD_SW - keep_neg
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
        for ax, label_val, title, cmap in [
            (axes[0], 1, "Đánh giá Positive — WordCloud (Train)", "YlGn"),
            (axes[1], 0, "Đánh giá Negative — WordCloud (Train)", "OrRd"),
        ]:
            text_blob = " ".join(eda_df.loc[eda_df["label"] == label_val, "text"].tolist())
            wc = WordCloud(
                width=900,
                height=500,
                background_color="white",
                stopwords=wc_sw,
                colormap=cmap,
                max_words=120,
                collocations=True,
                random_state=RANDOM_STATE,
            ).generate(text_blob)
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        plt.suptitle(
            "Hình 4. Từ vựng nổi bật giữa Positive và Negative trên tập Train",
            fontsize=14,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        plt.savefig(fig_path, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig)
        return
    except ImportError:
        pass

    # Fallback thuần Matplotlib: tách từ bỏ SENTIMENT_SW để giữ lại phủ định và tính từ cảm xúc
    pos_docs = eda_df.loc[eda_df["label"] == 1, "text_key"].map(
        lambda s: " ".join(t for t in s.split() if t not in SENTIMENT_SW and len(t) > 1)
    )
    neg_docs = eda_df.loc[eda_df["label"] == 0, "text_key"].map(
        lambda s: " ".join(t for t in s.split() if t not in SENTIMENT_SW and len(t) > 1)
    )
    lo_terms = compute_log_odds(pos_docs, neg_docs, ngram_range=(1, 1), min_df=4)
    top_pos = lo_terms.head(15).sort_values("z_score", ascending=True)
    top_neg = lo_terms.tail(15).sort_values("z_score", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    axes[0].barh(
        top_pos["term"],
        top_pos["z_score"],
        color=PALETTE_SENT["Positive"],
        edgecolor="black",
        linewidth=0.4,
        alpha=0.9,
    )
    for idx, row in enumerate(top_pos.itertuples(index=False)):
        axes[0].text(
            row.z_score + 0.08,
            idx,
            f"Pos:{int(row.pos_count)} | Neg:{int(row.neg_count)}",
            va="center",
            fontsize=8.5,
            color="#1F2937",
        )
    axes[0].set_xlim(0, float(top_pos["z_score"].max()) * 1.32)
    axes[0].set_title("A. Top 15 từ vựng đặc trưng nhất cho Positive (Train)")
    axes[0].set_xlabel("Weighted Log-Odds Z-score")
    axes[0].grid(axis="x", linestyle="--", alpha=0.5)

    axes[1].barh(
        top_neg["term"],
        top_neg["z_score"].abs(),
        color=PALETTE_SENT["Negative"],
        edgecolor="black",
        linewidth=0.4,
        alpha=0.9,
    )
    for idx, row in enumerate(top_neg.itertuples(index=False)):
        axes[1].text(
            abs(row.z_score) + 0.08,
            idx,
            f"Neg:{int(row.neg_count)} | Pos:{int(row.pos_count)}",
            va="center",
            fontsize=8.5,
            color="#1F2937",
        )
    axes[1].set_xlim(0, float(top_neg["z_score"].abs().max()) * 1.32)
    axes[1].set_title("B. Top 15 từ vựng đặc trưng nhất cho Negative (Train)")
    axes[1].set_xlabel("|Weighted Log-Odds Z-score| (nghiêng về Negative)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.5)

    plt.suptitle(
        "Hình 4. So sánh từ vựng đặc trưng giữa Positive và Negative (tập Train, giữ từ phủ định)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(fig_path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def run_eda(
    train_df: pd.DataFrame,
    figures_dir: str | Path,
    results_dir: str | Path | None = None,
    show: bool = False,
) -> dict[str, Any]:
    """Thực hiện toàn bộ EDA chỉ trên train_df và sinh fig01..fig05."""
    _configure_plot_style()
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    if results_dir is not None:
        Path(results_dir).mkdir(parents=True, exist_ok=True)

    eda_df = train_df.copy()
    if "sentiment" not in eda_df.columns:
        eda_df["sentiment"] = eda_df["label"].map({0: "Negative", 1: "Positive"})
    if "text_key" not in eda_df.columns:
        eda_df["text_key"] = eda_df["text"].map(normalize_base)
    if "word_len" not in eda_df.columns:
        eda_df["word_len"] = eda_df["text"].str.split().str.len()

    eda_df["char_len"] = eda_df["text"].str.len()
    eda_df["avg_word_len"] = eda_df["text"].apply(
        lambda s: float(np.mean([len(w) for w in re.findall(r"[A-Za-z0-9]+", s)]))
        if re.findall(r"[A-Za-z0-9]+", s)
        else 0.0
    )
    eda_df["has_excl"] = eda_df["text"].str.contains("!", regex=False).astype(int)
    eda_df["has_quest"] = eda_df["text"].str.contains("?", regex=False).astype(int)
    eda_df["has_allcaps"] = eda_df["text"].apply(lambda s: int(bool(re.search(r"\b[A-Z]{2,}\b", s))))
    eda_df["has_negation"] = eda_df["text"].str.contains(NEGATION_REGEX, case=False, regex=True).astype(int)
    eda_df["has_digit"] = eda_df["text"].str.contains(r"\d", regex=True).astype(int)

    # 1. Kiểm định phi tham số độ dài câu
    kw_stat, kw_p = stats.kruskal(
        eda_df.loc[eda_df["source"] == "Amazon", "word_len"],
        eda_df.loc[eda_df["source"] == "IMDb", "word_len"],
        eda_df.loc[eda_df["source"] == "Yelp", "word_len"],
    )
    mw_stat, mw_p = stats.mannwhitneyu(
        eda_df.loc[eda_df["label"] == 1, "word_len"],
        eda_df.loc[eda_df["label"] == 0, "word_len"],
        alternative="two-sided",
    )

    length_by_source = eda_df.groupby("source")["word_len"].describe(
        percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    )
    length_by_sentiment = eda_df.groupby("sentiment")["word_len"].describe(
        percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    )

    # Hình 1: Tổng quan phân bố nhãn, nguồn và độ dài văn bản
    fig1, axes = plt.subplots(2, 2, figsize=(14, 10))
    ct = pd.crosstab(eda_df["source"], eda_df["sentiment"])[["Negative", "Positive"]]
    ct.plot(
        kind="bar",
        ax=axes[0, 0],
        color=[PALETTE_SENT["Negative"], PALETTE_SENT["Positive"]],
        edgecolor="black",
        alpha=0.9,
    )
    axes[0, 0].set_title("A. Phân bố nhãn theo từng miền dữ liệu (Train)")
    axes[0, 0].set_xlabel("Miền dữ liệu")
    axes[0, 0].set_ylabel("Số lượng câu")
    axes[0, 0].tick_params(axis="x", rotation=0)
    axes[0, 0].set_ylim(0, float(ct.to_numpy().max()) * 1.18)
    axes[0, 0].legend(title=None, loc="upper right", ncol=2)
    for container in axes[0, 0].containers:
        axes[0, 0].bar_label(container, padding=3, fontsize=9)

    for src in ["Amazon", "Yelp", "IMDb"]:
        sub = eda_df.loc[eda_df["source"] == src, "word_len"]
        sns.kdeplot(
            sub,
            ax=axes[0, 1],
            label=f"{src} (mean={sub.mean():.1f}, med={sub.median():.0f})",
            color=PALETTE_SRC[src],
            fill=True,
            alpha=0.22,
            linewidth=2,
        )
    axes[0, 1].set_title(f"B. Phân phối độ dài câu (số từ) theo Miền (Kruskal-Wallis p = {kw_p:.1e})")
    axes[0, 1].set_xlabel("Số từ trong câu")
    axes[0, 1].set_ylabel("Mật độ (KDE)")
    axes[0, 1].set_xlim(0, 55)
    axes[0, 1].legend()

    src_order = ["Amazon", "IMDb", "Yelp"]
    box_positions: list[float] = []
    box_data: list[np.ndarray] = []
    box_colors: list[str] = []
    for idx, src in enumerate(src_order):
        for offset, sent in [(-0.18, "Negative"), (0.18, "Positive")]:
            vals = eda_df.loc[
                (eda_df["source"] == src) & (eda_df["sentiment"] == sent),
                "word_len",
            ].to_numpy()
            box_positions.append(idx + offset)
            box_data.append(vals)
            box_colors.append(PALETTE_SENT[sent])

    bp = axes[1, 0].boxplot(
        box_data,
        positions=box_positions,
        widths=0.30,
        patch_artist=True,
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.6},
        medianprops={"color": "#111827", "linewidth": 1.3},
    )
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    axes[1, 0].set_xticks(range(len(src_order)))
    axes[1, 0].set_xticklabels(src_order)
    axes[1, 0].legend(
        [bp["boxes"][0], bp["boxes"][1]],
        ["Negative", "Positive"],
        title="Cảm xúc",
        loc="upper left",
    )
    axes[1, 0].set_title("C. So sánh độ dài câu theo Miền và Cảm xúc")
    axes[1, 0].set_xlabel("Miền dữ liệu")
    axes[1, 0].set_ylabel("Số từ trong câu")
    axes[1, 0].set_ylim(0, 75)

    for sent in ["Negative", "Positive"]:
        sub = eda_df.loc[eda_df["sentiment"] == sent, "char_len"]
        sns.histplot(
            sub,
            bins=35,
            stat="density",
            kde=True,
            alpha=0.35,
            color=PALETTE_SENT[sent],
            label=f"{sent} (mean={sub.mean():.1f} ký tự)",
            ax=axes[1, 1],
        )
    axes[1, 1].set_title("D. Phân phối độ dài ký tự giữa Negative và Positive")
    axes[1, 1].set_xlabel("Số ký tự trong câu")
    axes[1, 1].set_ylabel("Mật độ")
    axes[1, 1].set_xlim(0, 320)
    axes[1, 1].legend()

    plt.suptitle(
        "Hình 1. Khám phá cấu trúc bộ dữ liệu UCI Sentiment Labelled Sentences (Tập Train)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig1_path = fig_dir / "fig01_eda_overview.png"
    plt.savefig(fig1_path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig1)

    # 2. Tín hiệu bề mặt & Chi-square
    signal_cols = {
        "has_negation": "Từ phủ định\n(not/no/never/n't)",
        "has_excl": "Dấu chấm than\n(!)",
        "has_allcaps": "Từ VIẾT HOA\n(ALL CAPS)",
        "has_digit": "Chứa chữ số\n(rating/số)",
        "has_quest": "Dấu chấm hỏi\n(?)",
    }
    sig_records: list[dict[str, Any]] = []
    for col, label in signal_cols.items():
        p_neg = float(eda_df.loc[eda_df["label"] == 0, col].mean() * 100.0)
        p_pos = float(eda_df.loc[eda_df["label"] == 1, col].mean() * 100.0)
        ct_sig = pd.crosstab(eda_df["label"], eda_df[col])
        chi2_stat, p_val, _, _ = stats.chi2_contingency(ct_sig)
        sig_records.append({
            "signal_key": col,
            "signal_label": label,
            "negative_pct": p_neg,
            "positive_pct": p_pos,
            "diff_pos_minus_neg": p_pos - p_neg,
            "chi2_stat": float(chi2_stat),
            "p_value": float(p_val),
        })
    sig_df = pd.DataFrame(sig_records)

    fig2, ax2 = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(sig_df))
    width = 0.36
    b1 = ax2.bar(
        x - width / 2,
        sig_df["negative_pct"],
        width=width,
        label="Negative (0)",
        color=PALETTE_SENT["Negative"],
        edgecolor="black",
        alpha=0.9,
    )
    b2 = ax2.bar(
        x + width / 2,
        sig_df["positive_pct"],
        width=width,
        label="Positive (1)",
        color=PALETTE_SENT["Positive"],
        edgecolor="black",
        alpha=0.9,
    )
    ax2.bar_label(b1, fmt="%.1f%%", padding=3, fontsize=9)
    ax2.bar_label(b2, fmt="%.1f%%", padding=3, fontsize=9)

    for i, p_val in enumerate(sig_df["p_value"]):
        stars = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
        top_y = max(sig_df.loc[i, "negative_pct"], sig_df.loc[i, "positive_pct"]) + 3.2
        ax2.text(i, top_y, stars, ha="center", va="bottom", fontsize=11, fontweight="bold", color="#222222")

    ax2.set_xticks(x)
    ax2.set_xticklabels(sig_df["signal_label"])
    ax2.set_ylabel("Tỷ lệ câu chứa tín hiệu (%)")
    ax2.set_ylim(0, float(sig_df[["negative_pct", "positive_pct"]].to_numpy().max()) + 9.0)
    ax2.set_title("Hình 2. So sánh tín hiệu cảm xúc bề mặt giữa Negative và Positive (*** p < 0.001, ** p < 0.01)")
    ax2.legend()
    plt.tight_layout()
    fig2_path = fig_dir / "fig02_surface_signals.png"
    plt.savefig(fig2_path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig2)

    # 3. Phân tích từ vựng & Weighted Log-Odds N-grams
    all_tokens = [tok for s in eda_df["text"] for tok in _basic_tokens(s)]
    token_counts = Counter(all_tokens)
    vocab_size = len(token_counts)
    hapax_count = sum(1 for c in token_counts.values() if c == 1)
    freq_le2_count = sum(1 for c in token_counts.values() if c <= 2)

    pos_texts = eda_df.loc[eda_df["label"] == 1, "text_key"]
    neg_texts = eda_df.loc[eda_df["label"] == 0, "text_key"]
    uni_lo = compute_log_odds(pos_texts, neg_texts, ngram_range=(1, 1), min_df=5)
    bi_lo = compute_log_odds(pos_texts, neg_texts, ngram_range=(2, 2), min_df=4)

    fig3, axes3 = plt.subplots(1, 2, figsize=(15, 7.5))
    for ax, df_lo, title in [
        (axes3[0], uni_lo, "A. Top 15 Unigrams phân tách cảm xúc mạnh nhất"),
        (axes3[1], bi_lo, "B. Top 15 Bigrams phân tách cảm xúc mạnh nhất"),
    ]:
        top_pos = df_lo.head(15)
        top_neg = df_lo.tail(15)
        plot_df = pd.concat([top_neg, top_pos]).sort_values("z_score")
        colors = [PALETTE_SENT["Positive"] if z > 0 else PALETTE_SENT["Negative"] for z in plot_df["z_score"]]
        ax.barh(plot_df["term"], plot_df["z_score"], color=colors, edgecolor="black", linewidth=0.4, alpha=0.9)
        ax.axvline(0, color="black", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Log-Odds Z-score (< 0: Đặc trưng Negative | > 0: Đặc trưng Positive)")
        ax.grid(axis="x", linestyle="--", alpha=0.5)

    plt.suptitle(
        "Hình 3. Phân tích từ vựng phân biệt cảm xúc theo Weighted Log-Odds Z-score (Train)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig3_path = fig_dir / "fig03_log_odds_ngrams.png"
    plt.savefig(fig3_path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig3)

    # Hình 4: Top từ vựng Positive vs Negative (WordCloud nếu có, fallback Matplotlib)
    fig4_path = fig_dir / "fig04_top_terms_sentiment.png"
    _plot_fig04_top_terms(eda_df, fig4_path, show=show)

    # Hình 5: Định luật Zipf & độ chồng lấn từ vựng liên miền (Jaccard)
    fig5, axes5 = plt.subplots(1, 2, figsize=(14, 5.2))
    freqs = np.array(sorted(token_counts.values(), reverse=True))
    ranks = np.arange(1, len(freqs) + 1)
    axes5[0].loglog(ranks, freqs, color="#264653", linewidth=2, label="Tần suất thực tế")
    axes5[0].loglog(ranks, freqs[0] / ranks, "--", color="#E76F51", linewidth=1.6, label="Đường chuẩn Zipf (1/rank)")
    axes5[0].axvline(
        int(np.sum(freqs >= 2)),
        color="#2A9D8F",
        linestyle=":",
        linewidth=1.6,
        label=f"Ngưỡng min_df=2 ({int(np.sum(freqs >= 2)):,} từ)",
    )
    axes5[0].set_title("A. Phân phối tần suất từ theo Định luật Zipf (Log-Log)")
    axes5[0].set_xlabel("Thứ hạng từ (Rank, log)")
    axes5[0].set_ylabel("Tần suất xuất hiện (Frequency, log)")
    axes5[0].legend()

    domain_vocabs: dict[str, set[str]] = {}
    srcs = ["Amazon", "IMDb", "Yelp"]
    for src in srcs:
        toks = {
            t
            for s in eda_df.loc[eda_df["source"] == src, "text"]
            for t in _basic_tokens(s)
            if t not in STANDARD_SW and len(t) > 1
        }
        domain_vocabs[src] = toks

    jacc_mat = pd.DataFrame(index=srcs, columns=srcs, dtype=float)
    annot_mat = pd.DataFrame(index=srcs, columns=srcs, dtype=str)
    for s1 in srcs:
        for s2 in srcs:
            inter = len(domain_vocabs[s1] & domain_vocabs[s2])
            union = len(domain_vocabs[s1] | domain_vocabs[s2])
            val = inter / union if union > 0 else 0.0
            jacc_mat.loc[s1, s2] = val
            annot_mat.loc[s1, s2] = f"{val:.3f}\n({inter:,} từ)"

    sns.heatmap(
        jacc_mat,
        annot=annot_mat,
        fmt="",
        cmap="Blues",
        vmin=0,
        vmax=1,
        linewidths=1,
        ax=axes5[1],
        cbar_kws={"label": "Jaccard Similarity"},
    )
    axes5[1].set_title("B. Độ chồng lấn từ vựng liên miền (Jaccard Similarity)")

    plt.suptitle(
        "Hình 5. Quy luật phân bố tần suất từ (Zipf) & Độ dịch chuyển từ vựng giữa 3 miền (Train)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig5_path = fig_dir / "fig05_zipf_and_domain_overlap.png"
    plt.savefig(fig5_path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig5)

    return {
        "n_train": int(len(eda_df)),
        "kruskal_stat": float(kw_stat),
        "kruskal_p": float(kw_p),
        "mannwhitney_stat": float(mw_stat),
        "mannwhitney_p": float(mw_p),
        "length_by_source": length_by_source,
        "length_by_sentiment": length_by_sentiment,
        "surface_signals": sig_df,
        "total_tokens": int(len(all_tokens)),
        "vocab_size": int(vocab_size),
        "hapax_count": int(hapax_count),
        "hapax_pct": float(hapax_count / vocab_size * 100.0) if vocab_size else 0.0,
        "freq_le2_count": int(freq_le2_count),
        "uni_log_odds": uni_lo,
        "bi_log_odds": bi_lo,
        "jaccard_matrix": jacc_mat,
        "figure_paths": [fig1_path, fig2_path, fig3_path, fig4_path, fig5_path],
    }


def run_preprocessing_ablation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    results_dir: str | Path,
    figures_dir: str | Path,
    show: bool = False,
) -> tuple[str, pd.DataFrame]:
    """Đánh giá 6 chiến lược tiền xử lý P0..P5 trên tập Validation và chọn chiến lược tối ưu."""
    _configure_plot_style()
    res_dir = Path(results_dir)
    fig_dir = Path(figures_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    y_train = train_df["label"].values
    y_val = val_df["label"].values

    probe_models = {
        "LogisticRegression": lambda: LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE),
        "MultinomialNB": lambda: MultinomialNB(alpha=1.0),
        "LinearSVC": lambda: LinearSVC(C=1.0, max_iter=5000, random_state=RANDOM_STATE),
    }

    records: list[dict[str, Any]] = []
    for mode in PREP_MODES:
        x_tr_txt = train_df["text"].apply(lambda s: preprocess_text(s, mode))
        x_va_txt = val_df["text"].apply(lambda s: preprocess_text(s, mode))
        empty_va = int((x_va_txt.str.len() == 0).sum())

        for feat_name, vec_cls in [("BoW", CountVectorizer), ("TF-IDF", TfidfVectorizer)]:
            vec = vec_cls(
                ngram_range=(1, 2),
                min_df=1,
                lowercase=True,
                token_pattern=r"(?u)\b\w+\b",
            )
            X_tr = vec.fit_transform(x_tr_txt)
            X_va = vec.transform(x_va_txt)
            vocab_n = int(X_tr.shape[1])

            for algo_name, model_fn in probe_models.items():
                clf = model_fn().fit(X_tr, y_train)
                preds = clf.predict(X_va)
                hp_desc = (
                    "ngram_range=(1,2), min_df=1, alpha=1.0"
                    if algo_name == "MultinomialNB"
                    else "ngram_range=(1,2), min_df=1, C=1.0"
                )
                records.append({
                    "Preprocessing": mode,
                    "Feature": feat_name,
                    "Algorithm": algo_name,
                    "Hyperparameters": hp_desc,
                    "Split": "Validation",
                    "Accuracy": float(accuracy_score(y_val, preds)),
                    "Precision": float(precision_score(y_val, preds, pos_label=1, zero_division=0)),
                    "Recall": float(recall_score(y_val, preds, pos_label=1, zero_division=0)),
                    "F1": float(f1_score(y_val, preds, pos_label=1, zero_division=0)),
                    "Macro_F1": float(f1_score(y_val, preds, average="macro", zero_division=0)),
                    "Vocab_Size": vocab_n,
                    "Empty_Val_Docs": empty_va,
                })

    ablation_df = pd.DataFrame(records)
    ablation_df.to_csv(res_dir / "preprocessing_ablation.csv", index=False)

    abl_pivot = ablation_df.groupby(["Preprocessing", "Feature"])["F1"].mean().unstack()
    abl_pivot["Mean_F1"] = abl_pivot.mean(axis=1)
    abl_pivot = abl_pivot.reindex(PREP_MODES)
    best_mode = str(abl_pivot["Mean_F1"].idxmax())

    # Hình 6: So sánh 6 chiến lược tiền xử lý trên Validation
    fig6, axes6 = plt.subplots(1, 2, figsize=(15, 5.5))
    abl_pivot[["BoW", "TF-IDF"]].plot(
        kind="bar",
        ax=axes6[0],
        color=[PALETTE_FEAT["BoW"], PALETTE_FEAT["TF-IDF"]],
        edgecolor="black",
        alpha=0.9,
        width=0.72,
    )
    axes6[0].set_title("A. So sánh 6 chiến lược tiền xử lý (Trung bình Val F1 trên 3 mô hình)")
    axes6[0].set_ylabel("Validation F1-score")
    axes6[0].set_xlabel("")
    axes6[0].set_ylim(0.74, max(0.92, float(abl_pivot[["BoW", "TF-IDF"]].to_numpy().max()) + 0.05))
    axes6[0].legend(title=None, loc="upper left", ncol=2)
    axes6[0].tick_params(axis="x", rotation=22)
    for container in axes6[0].containers:
        axes6[0].bar_label(container, fmt="%.4f", padding=3, fontsize=8.5, rotation=90)

    sub_tfidf = (
        ablation_df[ablation_df["Feature"] == "TF-IDF"]
        .pivot(index="Preprocessing", columns="Algorithm", values="F1")
        .reindex(PREP_MODES)
    )
    sub_tfidf.plot(marker="o", linewidth=2.2, markersize=7, ax=axes6[1])
    axes6[1].set_title("B. Độ nhạy của từng mô hình với tiền xử lý (TF-IDF, Validation)")
    axes6[1].set_ylabel("Validation F1-score")
    axes6[1].set_xlabel("")
    axes6[1].set_ylim(0.74, max(0.91, float(sub_tfidf.to_numpy().max()) + 0.03))
    axes6[1].tick_params(axis="x", rotation=22)
    axes6[1].grid(True, linestyle="--", alpha=0.5)

    plt.suptitle(
        "Hình 6. Thí nghiệm Ablation lựa chọn chiến lược tiền xử lý trên Validation Set",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(fig_dir / "fig06_preprocessing_ablation.png", bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig6)

    return best_mode, ablation_df


def apply_best_preprocessing(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    best_mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Áp dụng chiến lược tiền xử lý tối ưu để tạo cột clean_text và kiểm tra chống rò rỉ."""
    tr_out = train_df.copy()
    va_out = val_df.copy()
    te_out = test_df.copy()

    tr_out["clean_text"] = tr_out["text"].apply(lambda s: preprocess_text(s, best_mode))
    va_out["clean_text"] = va_out["text"].apply(lambda s: preprocess_text(s, best_mode))
    te_out["clean_text"] = te_out["text"].apply(lambda s: preprocess_text(s, best_mode))

    tr_set = set(tr_out["clean_text"])
    va_set = set(va_out["clean_text"])
    te_set = set(te_out["clean_text"])
    if (tr_set & va_set) or (tr_set & te_set) or (va_set & te_set):
        raise AssertionError("Phát hiện trùng lặp clean_text giữa các tập Train/Validation/Test.")
    return tr_out, va_out, te_out
