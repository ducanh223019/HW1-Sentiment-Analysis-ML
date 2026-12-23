"""Kiểm thử độc lập (M1.5) cho tiền xử lý dữ liệu, EDA và Preprocessing Ablation.

Kiểm chứng hợp đồng tại SPEC.md §4.1, §4.2 và §6 cho src/data_prep.py và src/eda.py.
"""

from __future__ import annotations

import builtins
import inspect
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import (  # noqa: E402
    NLTK_ENGLISH_STOPWORDS,
    PREP_MODES,
    RANDOM_STATE,
    SENTIMENT_KEEP_WORDS,
    SENTIMENT_SW,
    SOURCE_FILES,
    STANDARD_SW,
    audit_naive_vs_safe_read,
    deduplicate_data,
    lemma_token,
    load_raw_data,
    normalize_base,
    preprocess_text,
    split_data,
)
from src.eda import (  # noqa: E402
    apply_best_preprocessing,
    run_eda,
    run_preprocessing_ablation,
    save_data_statistics,
)

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return load_raw_data(DATA_DIR)


@pytest.fixture(scope="module")
def clean_and_splits(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_clean, dedup_stats, _ = deduplicate_data(raw_df, return_report=True)
    train_df, val_df, test_df, split_summary, leak_df, near_dup = split_data(
        df_clean, random_state=RANDOM_STATE, return_report=True
    )
    return df_clean, dedup_stats, train_df, val_df, test_df, split_summary, leak_df


# ---------------------------------------------------------------------------
# 1. Tải dữ liệu an toàn & Kiểm toán lỗi đọc naive (SPEC §4.1.1 & §4.2)
# ---------------------------------------------------------------------------


def test_load_raw_data_counts_and_integrity(raw_df: pd.DataFrame) -> None:
    assert len(raw_df) == 3000
    assert list(raw_df.columns) == ["raw_text", "text", "label", "source"]
    assert raw_df.isna().sum().sum() == 0

    src_counts = raw_df["source"].value_counts().to_dict()
    assert src_counts == {"Amazon": 1000, "IMDb": 1000, "Yelp": 1000}

    lbl_counts = raw_df["label"].value_counts().to_dict()
    assert lbl_counts == {0: 1500, 1: 1500}

    # Mỗi miền đều cân bằng 500/500
    ct = pd.crosstab(raw_df["source"], raw_df["label"])
    assert (ct[0] == 500).all()
    assert (ct[1] == 500).all()


def test_imdb_x85_control_char_no_splitlines_bug(tmp_path: Path) -> None:
    # Xác nhận file IMDb thật chứa ký tự \x85 làm str.splitlines() tách sai số dòng
    imdb_raw = (DATA_DIR / "imdb_labelled.txt").read_text(encoding="utf-8")
    assert "\x85" in imdb_raw
    assert len(imdb_raw.splitlines()) > 1000

    # Kiểm tra hộp đen trên dữ liệu giả lập chứa \x85 ở giữa câu
    for src, fname in SOURCE_FILES.items():
        lines = [f"Great {src} item {i}\t{i % 2}" for i in range(999)]
        lines.append(f"Weird\x85pause in {src} review\t1")
        (tmp_path / fname).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

    df_synth = load_raw_data(tmp_path)
    assert len(df_synth) == 3000
    assert df_synth["text"].str.contains("\x85", regex=False).sum() == 3


def test_audit_naive_vs_safe_read_imdb_252_loss() -> None:
    audit_df = audit_naive_vs_safe_read(DATA_DIR).set_index("source")
    assert list(audit_df.index) == ["Amazon", "IMDb", "Yelp"]
    assert (audit_df["safe_rows"] == 1000).all()
    assert (audit_df["malformed_rows"] == 0).all()

    assert audit_df.loc["IMDb", "naive_rows"] == 748
    assert audit_df.loc["IMDb", "lost_rows"] == 252
    assert audit_df.loc["Amazon", "lost_rows"] == 0
    assert audit_df.loc["Yelp", "lost_rows"] == 0


# ---------------------------------------------------------------------------
# 2. Khử trùng lặp 3 mức & Kiểm tra xung đột nhãn (SPEC §4.1.3 & §4.2)
# ---------------------------------------------------------------------------


def test_deduplicate_data_removes_33_rows_zero_conflicts(
    clean_and_splits: tuple,
) -> None:
    df_clean, dedup_stats, *_ = clean_and_splits
    assert dedup_stats["raw_rows"] == 3000
    assert dedup_stats["removed_rows"] == 33
    assert dedup_stats["clean_rows"] == 2967
    assert dedup_stats["label_conflicts"] == 0
    assert len(df_clean) == 2967
    assert (df_clean["text_key"] != "").all()
    assert df_clean["text_key"].is_unique


def test_deduplicate_data_rejects_label_conflict_and_empty_key() -> None:
    conflict_df = pd.DataFrame([
        {"raw_text": "Great!", "text": "Great!", "label": 1, "source": "Yelp"},
        {"raw_text": "great", "text": "great", "label": 0, "source": "Amazon"},
    ])
    with pytest.raises(AssertionError):
        deduplicate_data(conflict_df)

    empty_df = pd.DataFrame([
        {"raw_text": "!!!", "text": "!!!", "label": 1, "source": "Yelp"},
    ])
    with pytest.raises(AssertionError):
        deduplicate_data(empty_df)


# ---------------------------------------------------------------------------
# 3. Chia tách 70/15/15 chống rò rỉ theo leak_group (SPEC §4.1.4 & §4.2)
# ---------------------------------------------------------------------------


def test_split_data_stratified_group_zero_overlap(
    clean_and_splits: tuple,
) -> None:
    df_clean, _, train_df, val_df, test_df, split_summary, leak_df = clean_and_splits
    assert len(train_df) + len(val_df) + len(test_df) == len(df_clean) == 2967

    # Tỷ lệ ~70 / 15 / 15
    assert abs(len(train_df) / len(df_clean) - 0.70) < 0.01
    assert abs(len(val_df) / len(df_clean) - 0.15) < 0.01
    assert abs(len(test_df) / len(df_clean) - 0.15) < 0.01

    # 0/0/0 overlap ở cả 3 mức
    assert leak_df[["train_val_overlap", "train_test_overlap", "val_test_overlap"]].to_numpy().sum() == 0
    for col in ("text", "text_key", "leak_group"):
        s_tr, s_va, s_te = set(train_df[col]), set(val_df[col]), set(test_df[col])
        assert not (s_tr & s_va)
        assert not (s_tr & s_te)
        assert not (s_va & s_te)

    # Cân bằng tỷ lệ nhãn và tỷ lệ miền giữa Train / Val / Test
    for part in (train_df, val_df, test_df):
        pos_rate = float(part["label"].mean())
        assert 0.47 <= pos_rate <= 0.53
        src_share = part["source"].value_counts(normalize=True)
        for src in ("Amazon", "IMDb", "Yelp"):
            assert 0.30 <= float(src_share[src]) <= 0.36

    # Kiểm tra tính tái lập
    tr2, va2, te2 = split_data(df_clean, random_state=RANDOM_STATE)
    assert tr2["text"].tolist() == train_df["text"].tolist()
    assert va2["text"].tolist() == val_df["text"].tolist()
    assert te2["text"].tolist() == test_df["text"].tolist()


# ---------------------------------------------------------------------------
# 4. Tiền xử lý P0..P5 hoạt động offline không cần NLTK (SPEC §2, §4.1.2, §4.2)
# ---------------------------------------------------------------------------


def test_offline_stopwords_and_preprocessing_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(NLTK_ENGLISH_STOPWORDS) == 179
    assert len(STANDARD_SW) == 179
    assert SENTIMENT_SW == STANDARD_SW - SENTIMENT_KEEP_WORDS

    # Chặn hoàn toàn import nltk để chứng minh chạy offline 100%
    real_import = builtins.__import__

    def _block_nltk(name: str, *args, **kwargs):
        if name == "nltk" or name.startswith("nltk."):
            raise ImportError("Blocked nltk for offline test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_nltk)
    import src.data_prep as dp_mod

    monkeypatch.setattr(dp_mod, "_WORDNET_LEMMATIZER", None)

    # P2 loại "not", P3/P5 giữ "not"
    p2_crust = preprocess_text("Crust is not good.", "P2_Clean_StandardSW")
    p3_crust = preprocess_text("Crust is not good.", "P3_Clean_SentimentSW")
    assert "not" not in p2_crust.split()
    assert p2_crust == "crust good"
    assert "not" in p3_crust.split()
    assert p3_crust == "crust not good"

    # Bảo toàn điểm rating 10/10 -> rating_10_10 ở P1..P5
    for mode in PREP_MODES[1:]:
        assert preprocess_text("10/10", mode) == "rating_10_10"

    # Mở rộng viết tắt (có và không có dấu nháy)
    assert preprocess_text("Don't buy it, won't work!", "P1_Clean_KeepAll") == "do not buy it will not work"
    assert preprocess_text("dont buy cant wait", "P1_Clean_KeepAll") == "do not buy cannot wait"

    # Chuẩn hóa ký tự kéo dài, dấu phụ, cp1252 dash
    assert normalize_base("Café—sooooo good!!") == "cafe soo good"

    # Quy tắc lemmatization offline an toàn cho từ ngắn & đuôi -ss/-us/-is
    assert lemma_token("was") == "was"
    assert lemma_token("has") == "has"
    assert lemma_token("less") == "less"
    assert lemma_token("bus") == "bus"
    assert lemma_token("this") == "this"
    assert lemma_token("films") == "film"
    assert lemma_token("restaurants") == "restaurant"
    assert lemma_token("batteries") == "battery"
    assert lemma_token("boxes") == "box"
    assert lemma_token("dishes") == "dish"


# ---------------------------------------------------------------------------
# 5. EDA chỉ chạy trên Train & sinh fig01..fig05 (SPEC §4.1.5 & §4.2)
# ---------------------------------------------------------------------------


def test_run_eda_train_only_contract_and_figures(
    clean_and_splits: tuple,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, train_df, val_df, test_df, *_ = clean_and_splits

    # Kiểm tra tĩnh chữ ký hàm: không nhận val_df / test_df
    sig_params = list(inspect.signature(run_eda).parameters.keys())
    assert sig_params[0] == "train_df"
    assert "val_df" not in sig_params
    assert "test_df" not in sig_params

    # Ép nhánh fallback Matplotlib cho fig04 nếu wordcloud không có / bị chặn
    real_import = builtins.__import__

    def _block_wc(name: str, *args, **kwargs):
        if name == "wordcloud":
            raise ImportError("Blocked wordcloud")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_wc)

    fig_dir = tmp_path / "figures"
    res_dir = tmp_path / "results"
    eda_res = run_eda(train_df, figures_dir=fig_dir, results_dir=res_dir, show=False)

    assert eda_res["n_train"] == len(train_df) == 2079
    assert np.isfinite(eda_res["kruskal_stat"]) and eda_res["kruskal_p"] < 1e-5
    assert np.isfinite(eda_res["mannwhitney_stat"]) and 0.0 <= eda_res["mannwhitney_p"] <= 1.0

    sig_df = eda_res["surface_signals"]
    assert len(sig_df) == 5
    assert np.isfinite(sig_df["chi2_stat"]).all()
    assert np.isfinite(sig_df["p_value"]).all()

    expected_figs = [
        "fig01_eda_overview.png",
        "fig02_surface_signals.png",
        "fig03_log_odds_ngrams.png",
        "fig04_top_terms_sentiment.png",
        "fig05_zipf_and_domain_overlap.png",
    ]
    for fname in expected_figs:
        fpath = fig_dir / fname
        assert fpath.exists(), f"Thiếu {fname}"
        assert fpath.stat().st_size > 10_000


# ---------------------------------------------------------------------------
# 6. Preprocessing Ablation trên Validation & apply_best_preprocessing (SPEC §4.1.6, §4.2, §6)
# ---------------------------------------------------------------------------


def test_preprocessing_ablation_and_apply_best(
    clean_and_splits: tuple,
    tmp_path: Path,
) -> None:
    df_clean, _, train_df, val_df, test_df, *_ = clean_and_splits

    res_dir = tmp_path / "results"
    fig_dir = tmp_path / "figures"

    # Kiểm tra save_data_statistics schema & giá trị
    stats_df = save_data_statistics(
        load_raw_data(DATA_DIR), df_clean, train_df, val_df, test_df, res_dir
    )
    assert list(stats_df.columns) == ["Split", "Total", "Negative", "Positive", "Amazon", "IMDb", "Yelp"]
    assert stats_df.set_index("Split")["Total"].to_dict() == {
        "Raw": 3000,
        "Deduplicated": 2967,
        "Train": 2079,
        "Validation": 445,
        "Test": 443,
    }

    best_mode, abl_df = run_preprocessing_ablation(
        train_df, val_df, results_dir=res_dir, figures_dir=fig_dir, show=False
    )

    expected_cols = [
        "Preprocessing", "Feature", "Algorithm", "Hyperparameters", "Split",
        "Accuracy", "Precision", "Recall", "F1", "Macro_F1", "Vocab_Size", "Empty_Val_Docs",
    ]
    assert list(abl_df.columns) == expected_cols
    assert len(abl_df) == 36
    assert set(abl_df["Split"]) == {"Validation"}
    assert (abl_df["Empty_Val_Docs"] == 0).all()
    assert (fig_dir / "fig06_preprocessing_ablation.png").exists()

    mean_f1 = abl_df.groupby("Preprocessing")["F1"].mean()
    assert mean_f1["P3_Clean_SentimentSW"] > mean_f1["P2_Clean_StandardSW"]
    assert mean_f1["P5_Clean_SentimentSW_Lemma"] > mean_f1["P2_Clean_StandardSW"]
    assert best_mode in {"P3_Clean_SentimentSW", "P5_Clean_SentimentSW_Lemma"}
    assert best_mode == str(mean_f1.idxmax())

    tr_out, va_out, te_out = apply_best_preprocessing(train_df, val_df, test_df, best_mode)
    s_tr, s_va, s_te = set(tr_out["clean_text"]), set(va_out["clean_text"]), set(te_out["clean_text"])
    assert not (s_tr & s_va)
    assert not (s_tr & s_te)
    assert not (s_va & s_te)


# ---------------------------------------------------------------------------
# 7. Kiểm tra file results/ đã sinh & đối chiếu parity với HW01-MLClass
# ---------------------------------------------------------------------------


def test_committed_results_schemas_and_reference_parity(clean_and_splits: tuple) -> None:
    _, _, train_df, val_df, *_ = clean_and_splits

    stats_csv = pd.read_csv(RESULTS_DIR / "data_statistics.csv")
    assert list(stats_csv.columns) == ["Split", "Total", "Negative", "Positive", "Amazon", "IMDb", "Yelp"]
    assert stats_csv.set_index("Split")["Total"].to_dict() == {
        "Raw": 3000,
        "Deduplicated": 2967,
        "Train": 2079,
        "Validation": 445,
        "Test": 443,
    }

    abl_csv = pd.read_csv(RESULTS_DIR / "preprocessing_ablation.csv")
    assert list(abl_csv.columns) == [
        "Preprocessing", "Feature", "Algorithm", "Hyperparameters", "Split",
        "Accuracy", "Precision", "Recall", "F1", "Macro_F1", "Vocab_Size", "Empty_Val_Docs",
    ]
    assert len(abl_csv) == 36
    assert set(abl_csv["Split"]) == {"Validation"}

    # Đối chiếu parity với các giá trị tham chiếu P0..P3 từ HW01-MLClass
    expected_vocab_p0_p3 = {
        "P0_Raw": 19362,
        "P1_Clean_KeepAll": 19169,
        "P2_Clean_StandardSW": 14090,
        "P3_Clean_SentimentSW": 14782,
    }
    for mode, vocab_n in expected_vocab_p0_p3.items():
        sub = abl_csv[abl_csv["Preprocessing"] == mode]
        assert set(sub["Vocab_Size"]) == {vocab_n}

    # P3 MultinomialNB BoW & TF-IDF F1 khớp chính xác HW01-MLClass
    p3_bow_nb = abl_csv.loc[
        (abl_csv["Preprocessing"] == "P3_Clean_SentimentSW")
        & (abl_csv["Feature"] == "BoW")
        & (abl_csv["Algorithm"] == "MultinomialNB"),
        "F1",
    ].iloc[0]
    assert p3_bow_nb == pytest.approx(0.8513513513513513, abs=1e-12)

    p3_tfidf_nb = abl_csv.loc[
        (abl_csv["Preprocessing"] == "P3_Clean_SentimentSW")
        & (abl_csv["Feature"] == "TF-IDF")
        & (abl_csv["Algorithm"] == "MultinomialNB"),
        "F1",
    ].iloc[0]
    assert p3_tfidf_nb == pytest.approx(0.8488888888888889, abs=1e-12)

    # Không còn thông tin sinh viên cũ trong src/
    for py_file in (PROJECT_ROOT / "src").glob("*.py"):
        content = py_file.read_text(encoding="utf-8").lower()
        assert "2451062013" not in content
        assert "huy hoang" not in content
        assert "huy hoàng" not in content
