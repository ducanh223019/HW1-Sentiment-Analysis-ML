"""Tiền xử lý dữ liệu, đọc file TSV an toàn, khử trùng lặp và phân chia chống rò rỉ.

Sinh viên thực hiện: Lê Nguyễn Đức Anh — MSSV: 2451060001.
"""

from __future__ import annotations

import os
import re
import unicodedata
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

DATASET_URL = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"

SOURCE_FILES: dict[str, str] = {
    "Amazon": "amazon_cells_labelled.txt",
    "IMDb": "imdb_labelled.txt",
    "Yelp": "yelp_labelled.txt",
}

PREP_MODES: list[str] = [
    "P0_Raw",
    "P1_Clean_KeepAll",
    "P2_Clean_StandardSW",
    "P3_Clean_SentimentSW",
    "P4_Clean_KeepAll_Lemma",
    "P5_Clean_SentimentSW_Lemma",
]

# Từ điển mở rộng viết tắt tiếng Anh (gồm cả dạng thiếu dấu nháy hay gặp trong review)
CONTRACTIONS: dict[str, str] = {
    "ain't": "is not",
    "aren't": "are not",
    "can't": "cannot",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "he'd": "he would",
    "he'll": "he will",
    "he's": "he is",
    "i'd": "i would",
    "i'll": "i will",
    "i'm": "i am",
    "i've": "i have",
    "isn't": "is not",
    "it'd": "it would",
    "it'll": "it will",
    "it's": "it is",
    "let's": "let us",
    "mightn't": "might not",
    "mustn't": "must not",
    "shan't": "shall not",
    "she'd": "she would",
    "she'll": "she will",
    "she's": "she is",
    "shouldn't": "should not",
    "that's": "that is",
    "there's": "there is",
    "they'd": "they would",
    "they'll": "they will",
    "they're": "they are",
    "they've": "they have",
    "wasn't": "was not",
    "we'd": "we would",
    "we'll": "we will",
    "we're": "we are",
    "we've": "we have",
    "weren't": "were not",
    "what's": "what is",
    "where's": "where is",
    "who's": "who is",
    "won't": "will not",
    "wouldn't": "would not",
    "you'd": "you would",
    "you'll": "you will",
    "you're": "you are",
    "you've": "you have",
    "here's": "here is",
    "how's": "how is",
    "could've": "could have",
    "should've": "should have",
    "would've": "would have",
    "dont": "do not",
    "didnt": "did not",
    "doesnt": "does not",
    "cant": "cannot",
    "wont": "will not",
    "isnt": "is not",
    "wasnt": "was not",
    "wouldnt": "would not",
    "couldnt": "could not",
    "im": "i am",
    "ive": "i have",
}
CONTRACTION_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in CONTRACTIONS) + r")\b")

# Danh sách chính xác 179 stopwords tiếng Anh của NLTK để chạy hoàn toàn offline
NLTK_ENGLISH_STOPWORDS: frozenset[str] = frozenset({
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "you're",
    "you've", "you'll", "you'd", "your", "yours", "yourself", "yourselves", "he",
    "him", "his", "himself", "she", "she's", "her", "hers", "herself", "it",
    "it's", "its", "itself", "they", "them", "their", "theirs", "themselves",
    "what", "which", "who", "whom", "this", "that", "that'll", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "having", "do", "does", "did", "doing", "a", "an", "the", "and",
    "but", "if", "or", "because", "as", "until", "while", "of", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "s", "t",
    "can", "will", "just", "don", "don't", "should", "should've", "now", "d",
    "ll", "m", "o", "re", "ve", "y", "ain", "aren", "aren't", "couldn",
    "couldn't", "didn", "didn't", "doesn", "doesn't", "hadn", "hadn't",
    "hasn", "hasn't", "haven", "haven't", "isn", "isn't", "ma", "mightn",
    "mightn't", "mustn", "mustn't", "needn", "needn't", "shan", "shan't",
    "shouldn", "shouldn't", "wasn", "wasn't", "weren", "weren't", "won",
    "won't", "wouldn", "wouldn't",
})


def _load_standard_stopwords() -> set[str]:
    """Dùng danh sách 179 stopwords NLTK (ưu tiên bộ nhúng offline, fallback nltk nếu sẵn sàng)."""
    try:
        from nltk.corpus import stopwords as nltk_sw  # type: ignore

        words = set(nltk_sw.words("english"))
        if len(words) == 179:
            return words
    except Exception:
        pass
    return set(NLTK_ENGLISH_STOPWORDS)


STANDARD_SW: set[str] = _load_standard_stopwords()

# Nhóm từ phủ định, tương phản và điều chỉnh cường độ cần giữ lại khi phân tích cảm xúc
SENTIMENT_KEEP_WORDS: set[str] = {
    "no", "not", "nor", "never", "neither", "nothing", "none", "nobody", "nowhere",
    "hardly", "barely", "scarcely", "cannot", "without",
    "but", "however", "although", "though", "yet",
    "very", "too", "more", "most", "less", "least", "only", "just", "ever", "again",
    "above", "below", "up", "down", "over", "under", "off", "against",
}
SENTIMENT_SW: set[str] = STANDARD_SW - SENTIMENT_KEEP_WORDS


def _build_wordnet_lemmatizer() -> Any:
    """Khởi tạo WordNetLemmatizer nếu có sẵn cục bộ; trả về None nếu chạy offline."""
    try:
        from nltk.stem import WordNetLemmatizer  # type: ignore

        lem = WordNetLemmatizer()
        # Kiểm tra nhanh corpus wordnet đã có sẵn chưa (không tải mạng)
        lem.lemmatize("movies")
        return lem
    except Exception:
        return None


_WORDNET_LEMMATIZER = _build_wordnet_lemmatizer()


def _simple_plural_lemma(tok: str) -> str:
    """Bộ chuẩn hóa số nhiều thuần Python dùng khi không có NLTK WordNet."""
    if tok in STANDARD_SW or len(tok) <= 3:
        return tok
    if tok.endswith(("ss", "us", "is")):
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith(("sses", "xes", "ches", "shes")) and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("s"):
        return tok[:-1]
    return tok


def lemma_token(tok: str) -> str:
    """Chuẩn hóa gốc từ (bỏ qua hư từ, từ ngắn <= 3 ký tự và đuôi -ss/-us/-is)."""
    if tok in STANDARD_SW or len(tok) <= 3 or tok.endswith(("ss", "us", "is")):
        return tok
    if _WORDNET_LEMMATIZER is not None:
        return _WORDNET_LEMMATIZER.lemmatize(tok)
    return _simple_plural_lemma(tok)


def ensure_dataset(data_dir: str | Path) -> Path:
    """Kiểm tra 3 file UCI trong data_dir; tự động tải zip từ UCI nếu bị thiếu."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    missing = [fname for fname in SOURCE_FILES.values() if not (data_path / fname).exists()]
    if missing:
        zip_path = data_path / "uci_sentiment.zip"
        try:
            urllib.request.urlretrieve(DATASET_URL, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.namelist():
                    fname = os.path.basename(member)
                    if fname in SOURCE_FILES.values() and "__MACOSX" not in member:
                        with zf.open(member) as src_f, open(data_path / fname, "wb") as dst_f:
                            dst_f.write(src_f.read())
        finally:
            if zip_path.exists():
                zip_path.unlink()
    still_missing = [fname for fname in SOURCE_FILES.values() if not (data_path / fname).exists()]
    if still_missing:
        raise FileNotFoundError(f"Không tìm thấy các file dữ liệu: {still_missing}")
    return data_path


def audit_naive_vs_safe_read(data_dir: str | Path) -> pd.DataFrame:
    """Đối chiếu cách đọc mặc định pd.read_csv(sep='\\t') với đọc an toàn từng dòng rsplit('\\t', 1)."""
    data_path = ensure_dataset(data_dir)
    audit_rows: list[dict[str, Any]] = []
    for src_name, fname in SOURCE_FILES.items():
        fpath = data_path / fname
        df_naive = pd.read_csv(fpath, sep="\t", header=None, names=["text", "label"])

        safe_labels: list[int] = []
        malformed = 0
        # Đọc trực tiếp từng dòng để không tách nhầm ký tự điều khiển \x85 như str.splitlines()
        with open(fpath, "r", encoding="utf-8") as f:
            for raw_line in f:
                if not raw_line.strip():
                    continue
                parts = raw_line.rstrip("\r\n").rsplit("\t", 1)
                if len(parts) != 2 or parts[1].strip() not in {"0", "1"}:
                    malformed += 1
                else:
                    safe_labels.append(int(parts[1].strip()))

        n_safe = len(safe_labels)
        n_neg = sum(1 for y in safe_labels if y == 0)
        n_pos = sum(1 for y in safe_labels if y == 1)
        audit_rows.append({
            "source": src_name,
            "filename": fname,
            "naive_rows": int(len(df_naive)),
            "safe_rows": int(n_safe),
            "lost_rows": int(n_safe - len(df_naive)),
            "malformed_rows": int(malformed),
            "negative": int(n_neg),
            "positive": int(n_pos),
        })
    return pd.DataFrame(audit_rows)


def load_raw_data(data_dir: str | Path) -> pd.DataFrame:
    """Đọc an toàn cả 3 file dữ liệu UCI bằng tách tab cuối từng dòng."""
    data_path = ensure_dataset(data_dir)
    dfs_safe: list[pd.DataFrame] = []

    for src_name, fname in SOURCE_FILES.items():
        fpath = data_path / fname
        parsed: list[dict[str, Any]] = []
        # Duyệt trực tiếp file handle để tránh str.splitlines() cắt nhầm ký tự \x85 trong imdb_labelled.txt
        with open(fpath, "r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, start=1):
                if not raw_line.strip():
                    continue
                line = raw_line.rstrip("\r\n")
                parts = line.rsplit("\t", 1)
                if len(parts) != 2 or parts[1].strip() not in {"0", "1"}:
                    raise ValueError(f"Dòng lỗi định dạng ở {fname}:{line_no}: {line!r}")
                parsed.append({
                    "raw_text": parts[0],
                    "text": parts[0].strip(),
                    "label": int(parts[1].strip()),
                    "source": src_name,
                })
        if len(parsed) != 1000:
            raise AssertionError(f"File {fname} phải có đúng 1000 dòng hợp lệ, thực tế: {len(parsed)}")
        dfs_safe.append(pd.DataFrame(parsed))

    df_raw = pd.concat(dfs_safe, ignore_index=True)
    if len(df_raw) != 3000:
        raise AssertionError(f"Tổng số dòng gốc phải là 3000, thực tế: {len(df_raw)}")
    if df_raw.isna().any().any():
        raise AssertionError("Phát hiện giá trị NaN trong dữ liệu gốc.")
    return df_raw


def normalize_base(text: str) -> str:
    """Chuẩn hóa cơ sở: lowercase, sửa ký tự cp1252/Unicode, bảo toàn rating và mở rộng viết tắt."""
    s = str(text).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    s = re.sub(r"[\u2013\u2014\u2026\x80-\x9f]", " ", s)
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    s = re.sub(r"\b(\d{1,2})\s*/\s*(\d{1,2})\b", r" rating_\1_\2 ", s)
    s = CONTRACTION_RE.sub(lambda m: CONTRACTIONS[m.group(0)], s)
    s = re.sub(r"[^a-z0-9_\s]", " ", s)
    s = re.sub(r"([a-z])\1{2,}", r"\1\1", s)
    return re.sub(r"\s+", " ", s).strip()


def preprocess_text(text: str, mode: str = "P1_Clean_KeepAll") -> str:
    """Tiền xử lý một câu theo 6 chế độ P0..P5 để phục vụ ablation và suy luận."""
    if mode == "P0_Raw":
        return str(text).lower().strip()
    s = normalize_base(text)
    tokens = s.split()
    if mode == "P1_Clean_KeepAll":
        return " ".join(tokens)
    if mode == "P2_Clean_StandardSW":
        return " ".join(t for t in tokens if t not in STANDARD_SW)
    if mode == "P3_Clean_SentimentSW":
        return " ".join(t for t in tokens if t not in SENTIMENT_SW)
    if mode == "P4_Clean_KeepAll_Lemma":
        return " ".join(lemma_token(t) for t in tokens)
    if mode == "P5_Clean_SentimentSW_Lemma":
        return " ".join(lemma_token(t) for t in tokens if t not in SENTIMENT_SW)
    raise ValueError(f"Chế độ tiền xử lý không hợp lệ: {mode}")


def deduplicate_data(
    df_raw: pd.DataFrame,
    return_report: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, int], pd.DataFrame]:
    """Khử trùng lặp theo 3 mức (nguyên văn, lowercase, normalize_base) và kiểm tra xung đột nhãn."""
    work = df_raw.copy()
    work["text_norm_dedup"] = (
        work["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    )
    work["text_key"] = work["text"].map(normalize_base)
    if not (work["text_key"] != "").all():
        raise AssertionError("Có câu bị rỗng sau bước chuẩn hóa normalize_base.")

    n_exact_dup = int(work.duplicated(subset=["raw_text"]).sum())
    n_strip_dup = int(work.duplicated(subset=["text"]).sum())
    n_norm_dup = int(work.duplicated(subset=["text_norm_dedup"]).sum())
    n_key_dup = int(work.duplicated(subset=["text_key"]).sum())

    label_nunique = work.groupby("text_key")["label"].nunique()
    n_conflicts = int((label_nunique > 1).sum())
    if n_conflicts != 0:
        raise AssertionError(f"Phát hiện {n_conflicts} nhóm câu trùng nhưng mâu thuẫn nhãn.")

    df_clean = work.drop_duplicates(subset=["text_key"], keep="first").reset_index(drop=True)
    df_clean["sentiment"] = df_clean["label"].map({0: "Negative", 1: "Positive"})
    df_clean["word_len"] = df_clean["text"].str.split().str.len()

    if not return_report:
        return df_clean

    dedup_stats = {
        "raw_rows": int(len(work)),
        "exact_raw_dups": n_exact_dup,
        "strip_dups": n_strip_dup,
        "norm_dups": n_norm_dup,
        "text_key_dups": n_key_dup,
        "label_conflicts": n_conflicts,
        "clean_rows": int(len(df_clean)),
        "removed_rows": int(len(work) - len(df_clean)),
    }

    anomaly_summary = pd.DataFrame([
        {"Đặc điểm kiểm toán": 'Chứa dấu ngoặc kép (")', "Số câu": int(df_clean["text"].str.contains('"', regex=False).sum())},
        {"Đặc điểm kiểm toán": "Chứa ký tự Non-ASCII (–, —, …, từ có dấu)", "Số câu": int(df_clean["text"].str.contains(r"[^\x00-\x7F]", regex=True).sum())},
        {"Đặc điểm kiểm toán": "Chứa chữ số / điểm rating (vd: 10/10, 5 stars)", "Số câu": int(df_clean["text"].str.contains(r"\d", regex=True).sum())},
        {"Đặc điểm kiểm toán": "Chứa dấu chấm than (!)", "Số câu": int(df_clean["text"].str.contains("!", regex=False).sum())},
        {"Đặc điểm kiểm toán": "Chứa dấu chấm hỏi (?)", "Số câu": int(df_clean["text"].str.contains("?", regex=False).sum())},
        {"Đặc điểm kiểm toán": "Chứa URL / HTML tag", "Số câu": int(df_clean["text"].str.contains(r"http|www\.|<[^>]+>", case=False, regex=True).sum())},
        {"Đặc điểm kiểm toán": "Câu chỉ có 1 từ (vd: '10/10', 'Awful.')", "Số câu": int((df_clean["text"].str.split().str.len() == 1).sum())},
        {"Đặc điểm kiểm toán": "Chứa viết tắt tiếng Anh (don't, won't, it's...)", "Số câu": int(df_clean["text"].str.contains(r"\b\w+'\w+\b", regex=True).sum())},
    ])
    anomaly_summary["Tỷ lệ (%)"] = (anomaly_summary["Số câu"] / len(df_clean) * 100).round(2)
    return df_clean, dedup_stats, anomaly_summary


def check_near_duplicates(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    threshold: float = 0.90,
) -> dict[str, int | float]:
    """Kiểm tra số câu Val/Test có độ tương đồng cosine ký tự (3,5) >= threshold với Train."""
    tr_keys = train_df["text_key"] if "text_key" in train_df.columns else train_df["text"].map(normalize_base)
    eval_df = pd.concat([val_df, test_df], ignore_index=True)
    eval_keys = eval_df["text_key"] if "text_key" in eval_df.columns else eval_df["text"].map(normalize_base)

    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(tr_keys)
    sim_mat = char_vec.transform(eval_keys) @ char_vec.transform(tr_keys).T
    max_sim = sim_mat.max(axis=1).toarray().ravel()
    n_near = int((max_sim >= threshold).sum())
    return {
        "threshold": float(threshold),
        "near_dup_count": n_near,
        "eval_total": int(len(eval_keys)),
        "max_similarity": float(max_sim.max()) if len(max_sim) > 0 else 0.0,
    }


def split_data(
    df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
    return_report: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int | float]]:
    """Chia dữ liệu 70/15/15 theo nhóm leak_group và phân tầng theo (source, label) trước EDA."""
    work = df.copy()
    if "text_key" not in work.columns:
        work["text_key"] = work["text"].map(normalize_base)
    work["strata"] = work["source"] + "_" + work["label"].astype(str)
    clean_key = work["text"].map(lambda s: preprocess_text(s, "P5_Clean_SentimentSW_Lemma"))
    work["leak_group"] = clean_key.where(clean_key != "", work["text_key"])

    groups = work.drop_duplicates("leak_group")[["leak_group", "strata"]]
    g_train, g_temp = train_test_split(
        groups,
        test_size=0.30,
        random_state=random_state,
        stratify=groups["strata"],
    )
    g_val, g_test = train_test_split(
        g_temp,
        test_size=0.50,
        random_state=random_state,
        stratify=g_temp["strata"],
    )

    train_df, val_df, test_df = [
        work[work["leak_group"].isin(g["leak_group"])]
        .sample(frac=1, random_state=random_state)
        .reset_index(drop=True)
        for g in (g_train, g_val, g_test)
    ]

    if len(train_df) + len(val_df) + len(test_df) != len(work):
        raise AssertionError("Tổng số mẫu sau khi chia không khớp với dữ liệu đầu vào.")

    leak_rows: list[dict[str, Any]] = []
    for col, desc in [
        ("text", "Câu gốc"),
        ("text_key", "Sau normalize_base"),
        ("leak_group", "Sau tiền xử lý mạnh nhất (P5)"),
    ]:
        tr_set, va_set, te_set = set(train_df[col]), set(val_df[col]), set(test_df[col])
        leak_rows.append({
            "level": desc,
            "train_val_overlap": len(tr_set & va_set),
            "train_test_overlap": len(tr_set & te_set),
            "val_test_overlap": len(va_set & te_set),
        })
    leak_df = pd.DataFrame(leak_rows)
    total_overlap = int(leak_df[["train_val_overlap", "train_test_overlap", "val_test_overlap"]].to_numpy().sum())
    if total_overlap != 0:
        raise AssertionError(f"Phát hiện rò rỉ dữ liệu giữa các tập: {leak_df.to_dict(orient='records')}")

    if not return_report:
        return train_df, val_df, test_df

    split_summary = pd.DataFrame([
        {
            "Split": name,
            "Total": int(len(part)),
            "Share_Pct": round(len(part) / len(work) * 100, 2),
            "Positive_Pct": round(float(part["label"].mean()) * 100, 2),
            "Amazon": int((part["source"] == "Amazon").sum()),
            "IMDb": int((part["source"] == "IMDb").sum()),
            "Yelp": int((part["source"] == "Yelp").sum()),
        }
        for name, part in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]
    ])
    near_dup_info = check_near_duplicates(train_df, val_df, test_df)
    return train_df, val_df, test_df, split_summary, leak_df, near_dup_info
