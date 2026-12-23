"""Gói mã nguồn cho bài tập HW1: Phân loại cảm xúc văn bản (BoW vs TF-IDF).

Sinh viên thực hiện: Lê Nguyễn Đức Anh — MSSV: 2451060001.
"""

from .data_prep import (
    CONTRACTIONS,
    DATASET_URL,
    NLTK_ENGLISH_STOPWORDS,
    PREP_MODES,
    RANDOM_STATE,
    SENTIMENT_KEEP_WORDS,
    SENTIMENT_SW,
    SOURCE_FILES,
    STANDARD_SW,
    audit_naive_vs_safe_read,
    check_near_duplicates,
    deduplicate_data,
    ensure_dataset,
    lemma_token,
    load_raw_data,
    normalize_base,
    preprocess_text,
    split_data,
)
from .eda import (
    PALETTE_FEAT,
    PALETTE_SENT,
    PALETTE_SRC,
    apply_best_preprocessing,
    compute_log_odds,
    run_eda,
    run_preprocessing_ablation,
    save_data_statistics,
)

__all__ = [
    "RANDOM_STATE",
    "DATASET_URL",
    "SOURCE_FILES",
    "CONTRACTIONS",
    "NLTK_ENGLISH_STOPWORDS",
    "STANDARD_SW",
    "SENTIMENT_KEEP_WORDS",
    "SENTIMENT_SW",
    "PREP_MODES",
    "PALETTE_FEAT",
    "PALETTE_SENT",
    "PALETTE_SRC",
    "ensure_dataset",
    "audit_naive_vs_safe_read",
    "load_raw_data",
    "normalize_base",
    "lemma_token",
    "preprocess_text",
    "deduplicate_data",
    "split_data",
    "check_near_duplicates",
    "compute_log_odds",
    "save_data_statistics",
    "run_eda",
    "run_preprocessing_ablation",
    "apply_best_preprocessing",
]
