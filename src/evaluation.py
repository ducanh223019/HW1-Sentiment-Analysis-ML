"""Đánh giá mô hình, tuning trên Validation, 5-fold CV, refit Train+Val, Test, kiểm định thống kê & phân tích lỗi.

Sinh viên thực hiện: Lê Nguyễn Đức Anh — MSSV: 2451060001.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, wilcoxon
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from .data_prep import RANDOM_STATE
from .modeling import (
    DUMMY_NAME,
    FEATURES,
    MODEL_GROUPS,
    build_pipeline,
    format_params,
    get_candidates,
    get_dummy_model,
    get_model_group,
    get_model_scope,
    get_models,
)

DOMAINS: list[str] = ["Amazon", "IMDb", "Yelp"]
DEPTH_ORDER: list[str] = ["5", "10", "20", "40", "None"]

NEGATION_ERR_RE = re.compile(
    r"\b(?:not|no|never|nor|neither|nothing|none|nobody|nowhere|"
    r"hardly|barely|scarcely|cannot|without|\w+n't)\b",
    flags=re.IGNORECASE,
)
CONTRAST_ERR_RE = re.compile(
    r"\b(?:but|however|although|though|yet|despite|except|unfortunately|still|while)\b",
    flags=re.IGNORECASE,
)
ALLCAPS_ERR_RE = re.compile(r"\b[A-Z]{2,}\b")


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_score: np.ndarray | None = None,
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """Tính đầy đủ bộ chỉ số phân loại nhị phân (gồm cả PR_AUC, LogLoss, Brier khi khả dụng)."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    roc_auc = np.nan
    pr_auc = np.nan
    ll = np.nan
    brier = np.nan

    if y_score is not None and len(np.unique(yt)) == 2:
        sc = np.asarray(y_score, dtype=float)
        roc_auc = float(roc_auc_score(yt, sc))
        pr_auc = float(average_precision_score(yt, sc))

    if y_proba is not None and len(yt) > 0:
        pr = np.clip(np.asarray(y_proba, dtype=float), 1e-15, 1.0 - 1e-15)
        ll = float(log_loss(yt, pr, labels=[0, 1]))
        brier = float(brier_score_loss(yt, np.asarray(y_proba, dtype=float)))

    return {
        "Accuracy": float(accuracy_score(yt, yp)),
        "Precision": float(precision_score(yt, yp, pos_label=1, zero_division=0)),
        "Recall": float(recall_score(yt, yp, pos_label=1, zero_division=0)),
        "F1": float(f1_score(yt, yp, pos_label=1, zero_division=0)),
        "Macro_F1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "LogLoss": ll,
        "Brier": brier,
    }


def get_prediction_proba(pipeline: Pipeline, X: Any) -> np.ndarray | None:
    """Trả về xác suất lớp dương nếu mô hình hỗ trợ predict_proba, ngược lại None."""
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(X)
        return np.asarray(proba, dtype=float)[:, 1]
    return None


def get_prediction_scores(pipeline: Pipeline, X: Any) -> np.ndarray | None:
    """Lấy điểm liên tục để tính ROC_AUC / PR_AUC (predict_proba -> decision_function -> None)."""
    proba = get_prediction_proba(pipeline, X)
    if proba is not None:
        return proba
    if hasattr(pipeline, "decision_function"):
        return np.asarray(pipeline.decision_function(X), dtype=float)
    return None


def fit_pipeline(
    model: BaseEstimator,
    feature: str,
    X_train: Any,
    y_train: Any,
    params: dict[str, Any] | str | None = None,
) -> tuple[Pipeline, float]:
    """Huấn luyện Pipeline mới hoàn toàn trên tập dữ liệu được phép học."""
    pipeline = build_pipeline(feature=feature, estimator=model, params=params)
    start = perf_counter()
    pipeline.fit(X_train, y_train)
    train_time = perf_counter() - start
    return pipeline, float(train_time)


def predict_and_evaluate(
    pipeline: Pipeline,
    X_eval: Any,
    y_eval: Any,
) -> tuple[np.ndarray, dict[str, float]]:
    """Dự đoán bằng Pipeline đã fit (không fit lại vectorizer hay classifier)."""
    start = perf_counter()
    y_pred = np.asarray(pipeline.predict(X_eval))
    infer_time = perf_counter() - start
    y_proba = get_prediction_proba(pipeline, X_eval)
    y_score = y_proba if y_proba is not None else get_prediction_scores(pipeline, X_eval)
    scores = compute_metrics(y_eval, y_pred, y_score=y_score, y_proba=y_proba)
    scores["Infer_Time_s"] = float(infer_time)
    return y_pred, scores


def train_and_evaluate(
    model: BaseEstimator,
    feature: str,
    X_train: Any,
    y_train: Any,
    X_eval: Any,
    y_eval: Any,
    params: dict[str, Any] | str | None = None,
) -> tuple[Pipeline, dict[str, float]]:
    """Huấn luyện Pipeline trên train và đánh giá trên eval."""
    pipeline, train_time = fit_pipeline(model, feature, X_train, y_train, params=params)
    _, scores = predict_and_evaluate(pipeline, X_eval, y_eval)
    scores["Train_Time_s"] = train_time
    return pipeline, scores


def bootstrap_ci(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    n_boot: int = 1000,
    random_state: int = RANDOM_STATE,
    alpha: float = 0.05,
) -> tuple[float, float, float, float]:
    """Tính khoảng tin cậy 95% theo bootstrap phân tầng và vector hóa hoàn toàn."""
    yt_arr = np.asarray(y_true, dtype=int)
    yp_arr = np.asarray(y_pred, dtype=int)
    n_samples = len(yt_arr)
    if n_samples == 0:
        return (np.nan, np.nan, np.nan, np.nan)

    rng = np.random.default_rng(random_state)
    idx_neg = np.where(yt_arr == 0)[0]
    idx_pos = np.where(yt_arr == 1)[0]

    if len(idx_neg) > 0 and len(idx_pos) > 0:
        boot_neg = rng.choice(idx_neg, size=(n_boot, len(idx_neg)), replace=True)
        boot_pos = rng.choice(idx_pos, size=(n_boot, len(idx_pos)), replace=True)
        boot_idx = np.concatenate([boot_neg, boot_pos], axis=1)
    else:
        boot_idx = rng.integers(0, n_samples, size=(n_boot, n_samples))

    yt_boot = yt_arr[boot_idx]
    yp_boot = yp_arr[boot_idx]

    acc_boot = (yt_boot == yp_boot).mean(axis=1)
    tp_boot = ((yt_boot == 1) & (yp_boot == 1)).sum(axis=1)
    denom = (yt_boot == 1).sum(axis=1) + (yp_boot == 1).sum(axis=1)
    f1_boot = np.where(denom > 0, (2.0 * tp_boot) / np.where(denom > 0, denom, 1), 0.0)

    q_low = 100.0 * (alpha / 2.0)
    q_high = 100.0 * (1.0 - alpha / 2.0)
    acc_low, acc_high = np.percentile(acc_boot, [q_low, q_high])
    f1_low, f1_high = np.percentile(f1_boot, [q_low, q_high])
    return float(acc_low), float(acc_high), float(f1_low), float(f1_high)


def tune_hyperparameters(
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    models: dict[str, BaseEstimator] | None = None,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Tìm kiếm lưới siêu tham số gọn trên Validation cho toàn bộ 14 thuật toán x 2 biểu diễn."""
    model_map = models if models is not None else get_models()
    feat_list = features if features is not None else FEATURES

    rows: list[dict[str, Any]] = []
    for algo_name, base_model in model_map.items():
        group_name = get_model_group(algo_name)
        scope_name = get_model_scope(algo_name)
        candidates = get_candidates(algo_name)
        for feature in feat_list:
            for candidate_id, params in enumerate(candidates):
                pipeline, val_scores = train_and_evaluate(
                    base_model,
                    feature,
                    X_train,
                    y_train,
                    X_val,
                    y_val,
                    params=params,
                )
                y_tr_pred = pipeline.predict(X_train)
                train_f1 = float(f1_score(y_train, y_tr_pred, pos_label=1, zero_division=0))
                rows.append({
                    "Algorithm": algo_name,
                    "Group": group_name,
                    "Scope": scope_name,
                    "Feature": feature,
                    "Stage": "Baseline_Val" if candidate_id == 0 else "Tuning_Val",
                    "Split": "Validation",
                    "Candidate_ID": int(candidate_id),
                    "Is_Default": bool(candidate_id == 0),
                    "Hyperparameters": format_params(params),
                    "Accuracy": val_scores["Accuracy"],
                    "Precision": val_scores["Precision"],
                    "Recall": val_scores["Recall"],
                    "F1": val_scores["F1"],
                    "Macro_F1": val_scores["Macro_F1"],
                    "ROC_AUC": val_scores["ROC_AUC"],
                    "PR_AUC": val_scores["PR_AUC"],
                    "LogLoss": val_scores["LogLoss"],
                    "Brier": val_scores["Brier"],
                    "Train_F1": train_f1,
                    "Train_Time_s": val_scores["Train_Time_s"],
                    "Infer_Time_s": val_scores["Infer_Time_s"],
                })
    return pd.DataFrame(rows)


def select_best_configs(tuning_df: pd.DataFrame) -> pd.DataFrame:
    """Chọn đúng 1 bộ siêu tham số tốt nhất cho mỗi cặp (Algorithm, Feature) chỉ dựa trên Validation."""
    if tuning_df.empty:
        raise ValueError("Bảng tuning rỗng, không thể lựa chọn cấu hình.")
    if "Split" not in tuning_df.columns or not tuning_df["Split"].eq("Validation").all():
        raise ValueError("Chỉ được lựa chọn siêu tham số từ dữ liệu Split == 'Validation'.")

    candidates = tuning_df.loc[tuning_df["Algorithm"].ne(DUMMY_NAME)].copy()
    if candidates.empty:
        raise ValueError("Không có ứng viên hợp lệ để lựa chọn.")

    defaults = (
        candidates.loc[candidates["Is_Default"].astype(bool)]
        .set_index(["Algorithm", "Feature"])["F1"]
        .to_dict()
    )

    ranked = candidates.sort_values(
        ["F1", "Macro_F1", "Candidate_ID"],
        ascending=[False, False, True],
        kind="stable",
    )
    best_raw = ranked.groupby(["Algorithm", "Feature"], sort=False).head(1).copy()

    algo_order = {name: idx for idx, name in enumerate(MODEL_GROUPS.keys())}
    feat_order = {name: idx for idx, name in enumerate(FEATURES)}
    best_raw["_algo_ord"] = best_raw["Algorithm"].map(lambda x: algo_order.get(x, 999))
    best_raw["_feat_ord"] = best_raw["Feature"].map(lambda x: feat_order.get(x, 999))
    best_raw = best_raw.sort_values(["_algo_ord", "_feat_ord"], kind="stable").reset_index(drop=True)

    out_rows: list[dict[str, Any]] = []
    for row in best_raw.itertuples(index=False):
        default_f1 = float(defaults.get((row.Algorithm, row.Feature), np.nan))
        val_f1 = float(row.F1)
        delta_default = val_f1 - default_f1 if np.isfinite(default_f1) else np.nan
        scope_val = row.Scope if hasattr(row, "Scope") else get_model_scope(row.Algorithm)
        out_rows.append({
            "Algorithm": row.Algorithm,
            "Group": row.Group,
            "Scope": scope_val,
            "Feature": row.Feature,
            "Split": "Validation",
            "Candidate_ID": int(row.Candidate_ID),
            "Is_Default": bool(row.Is_Default),
            "Hyperparameters": row.Hyperparameters,
            "Default_Val_F1": default_f1,
            "Val_Accuracy": float(row.Accuracy),
            "Val_Precision": float(row.Precision),
            "Val_Recall": float(row.Recall),
            "Val_F1": val_f1,
            "Val_Macro_F1": float(row.Macro_F1),
            "Val_ROC_AUC": float(row.ROC_AUC) if pd.notna(row.ROC_AUC) else np.nan,
            "Delta_Default_F1": float(delta_default) if np.isfinite(delta_default) else np.nan,
        })
    return pd.DataFrame(out_rows)


def build_decision_tree_depth_df(tuning_df: pd.DataFrame) -> pd.DataFrame:
    """Trích xuất đường cong phức tạp Train F1 vs Validation F1 của Decision Tree theo max_depth."""
    dt_df = tuning_df.loc[tuning_df["Algorithm"].eq("Decision Tree")].copy()
    if dt_df.empty:
        raise ValueError("Không tìm thấy kết quả tuning của Decision Tree.")

    dt_df["Max_Depth"] = dt_df["Hyperparameters"].map(lambda p: str(json.loads(p)["max_depth"]))
    dt_df["Val_F1"] = dt_df["F1"].astype(float)
    dt_df["Train_F1"] = dt_df["Train_F1"].astype(float)
    dt_df["Generalization_Gap"] = dt_df["Train_F1"] - dt_df["Val_F1"]

    feat_order = {name: idx for idx, name in enumerate(FEATURES)}
    depth_order = {d: idx for idx, d in enumerate(DEPTH_ORDER)}
    dt_df["_f_ord"] = dt_df["Feature"].map(lambda f: feat_order.get(f, 99))
    dt_df["_d_ord"] = dt_df["Max_Depth"].map(lambda d: depth_order.get(d, 99))
    dt_df = dt_df.sort_values(["_f_ord", "_d_ord"], kind="stable").reset_index(drop=True)

    return dt_df[
        [
            "Algorithm",
            "Feature",
            "Max_Depth",
            "Hyperparameters",
            "Split",
            "Train_F1",
            "Val_F1",
            "Generalization_Gap",
        ]
    ]


def compute_cv_stability(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    models: dict[str, BaseEstimator] | None = None,
    n_splits: int = 5,
    text_col: str = "clean_text",
    label_col: str = "label",
    domain_col: str = "source",
    group_col: str = "leak_group",
) -> pd.DataFrame:
    """Đánh giá độ ổn định bằng n-fold StratifiedGroupKFold trên Train + Validation (không đụng Test)."""
    model_map = models if models is not None else get_models()
    tv_df = pd.concat([train_df, val_df], ignore_index=True)
    X_tv = tv_df[text_col].reset_index(drop=True)
    y_tv = tv_df[label_col].astype(int).reset_index(drop=True)
    strat_key = (tv_df[domain_col].astype(str) + "_" + y_tv.astype(str)).to_numpy()
    if group_col in tv_df.columns:
        groups = tv_df[group_col].to_numpy()
    else:
        groups = np.arange(len(tv_df))

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    folds = list(sgkf.split(X_tv, strat_key, groups))

    rows: list[dict[str, Any]] = []
    for row in selected_df.itertuples(index=False):
        algo = row.Algorithm
        if algo == DUMMY_NAME:
            continue
        feature = row.Feature
        params = json.loads(row.Hyperparameters)
        base_est = model_map[algo]
        scope_val = row.Scope if hasattr(row, "Scope") else get_model_scope(algo)

        accs: list[float] = []
        f1s: list[float] = []
        aucs: list[float] = []

        for tr_idx, va_idx in folds:
            pipe, _ = fit_pipeline(
                base_est,
                feature,
                X_tv.iloc[tr_idx],
                y_tv.iloc[tr_idx],
                params=params,
            )
            y_fold_true = y_tv.iloc[va_idx].to_numpy()
            y_fold_pred = np.asarray(pipe.predict(X_tv.iloc[va_idx]))
            accs.append(float(accuracy_score(y_fold_true, y_fold_pred)))
            f1s.append(float(f1_score(y_fold_true, y_fold_pred, pos_label=1, zero_division=0)))
            sc = get_prediction_scores(pipe, X_tv.iloc[va_idx])
            if sc is not None and len(np.unique(y_fold_true)) == 2:
                aucs.append(float(roc_auc_score(y_fold_true, sc)))

        rows.append({
            "Algorithm": algo,
            "Group": row.Group,
            "Scope": scope_val,
            "Feature": feature,
            "Hyperparameters": format_params(params),
            "CV_Folds": int(n_splits),
            "CV_Accuracy_mean": float(np.mean(accs)),
            "CV_Accuracy_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "CV_F1_mean": float(np.mean(f1s)),
            "CV_F1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
            "CV_ROC_AUC_mean": float(np.mean(aucs)) if aucs else np.nan,
            "CV_ROC_AUC_std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else np.nan,
        })

    return (
        pd.DataFrame(rows)
        .sort_values(["CV_F1_mean", "CV_ROC_AUC_mean"], ascending=[False, False], kind="stable")
        .reset_index(drop=True)
    )


def build_final_configs(
    selected_df: pd.DataFrame,
    models: dict[str, BaseEstimator] | None = None,
) -> list[dict[str, Any]]:
    """Khóa danh sách 28 cấu hình đã chọn + Dummy baseline trước khi đụng vào tập Test."""
    model_map = models if models is not None else get_models()
    configs: list[dict[str, Any]] = []
    for row in selected_df.itertuples(index=False):
        params = json.loads(row.Hyperparameters)
        estimator = clone(model_map[row.Algorithm])
        scope_val = row.Scope if hasattr(row, "Scope") else get_model_scope(row.Algorithm)
        configs.append({
            "Algorithm": row.Algorithm,
            "Group": row.Group,
            "Scope": scope_val,
            "Feature": row.Feature,
            "estimator": estimator,
            "params": params,
            "Hyperparameters": format_params(params),
            "Val_F1": float(row.Val_F1),
        })

    dummy_params = {"strategy": "most_frequent"}
    configs.append({
        "Algorithm": DUMMY_NAME,
        "Group": "Baseline",
        "Scope": "Baseline",
        "Feature": "TF-IDF",
        "estimator": get_dummy_model(),
        "params": dummy_params,
        "Hyperparameters": format_params(dummy_params),
        "Val_F1": np.nan,
    })
    return configs


def categorize_sentiment_error(
    text: str,
    clean_text: str,
    actual_label: int,
    pred_label: int,
) -> str:
    """Phân loại lỗi dự đoán cảm xúc theo nhóm hiện tượng ngôn ngữ học."""
    _ = (actual_label, pred_label)
    raw = str(text)
    cleaned = str(clean_text)
    if NEGATION_ERR_RE.search(raw) or ("not" in cleaned.split()):
        return "Phủ định / Đảo cực"
    if CONTRAST_ERR_RE.search(raw):
        return "Tương phản / Nhượng bộ"
    if len(raw.split()) <= 4 or len(cleaned.split()) <= 2:
        return "Câu rất ngắn / Thiếu ngữ cảnh"
    if (
        ('"' in raw)
        or ("!" in raw)
        or ("?" in raw)
        or bool(ALLCAPS_ERR_RE.search(raw))
        or bool(re.search(r"\d", raw))
    ):
        return "Mỉa mai / Nhấn mạnh bề mặt"
    return "Từ hiếm / Ngữ cảnh phức hợp"


def evaluate_on_test(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    models: dict[str, BaseEstimator] | None = None,
    text_col: str = "clean_text",
    raw_text_col: str = "text",
    label_col: str = "label",
    domain_col: str = "source",
    n_boot: int = 1000,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[tuple[str, str], np.ndarray],
    dict[tuple[str, str], np.ndarray | None],
]:
    """Refit toàn bộ 28 cấu hình trên Train+Val (85%), đánh giá 1 lần trên Test cùng Dummy baseline."""
    configs = build_final_configs(selected_df, models=models)

    X_tr = train_df[text_col].reset_index(drop=True)
    y_tr = train_df[label_col].astype(int).reset_index(drop=True)
    X_full_train = pd.concat([train_df[text_col], val_df[text_col]], ignore_index=True)
    y_full_train = pd.concat([train_df[label_col], val_df[label_col]], ignore_index=True).astype(int)

    X_test = test_df[text_col].reset_index(drop=True)
    y_test = test_df[label_col].astype(int).to_numpy()
    raw_texts = test_df[raw_text_col].astype(str).to_numpy()
    clean_texts = test_df[text_col].astype(str).to_numpy()
    domains = test_df[domain_col].astype(str).to_numpy()

    test_rows: list[dict[str, Any]] = []
    domain_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    test_predictions: dict[tuple[str, str], np.ndarray] = {}
    test_scores_map: dict[tuple[str, str], np.ndarray | None] = {}

    for cfg in configs:
        algo = cfg["Algorithm"]
        group = cfg["Group"]
        scope = cfg["Scope"]
        feature = cfg["Feature"]
        estimator = cfg["estimator"]
        params = cfg["params"]
        hp_json = cfg["Hyperparameters"]
        val_f1 = cfg["Val_F1"]

        # 1. Refit chính thức trên Train + Validation (85%) và đánh giá trên Test
        full_pipeline, train_time_s = fit_pipeline(
            estimator, feature, X_full_train, y_full_train, params=params
        )
        y_pred, test_scores = predict_and_evaluate(full_pipeline, X_test, y_test)
        test_predictions[(algo, feature)] = y_pred
        test_scores_map[(algo, feature)] = get_prediction_scores(full_pipeline, X_test)

        acc_low, acc_high, f1_low, f1_high = bootstrap_ci(
            y_test, y_pred, n_boot=n_boot, random_state=RANDOM_STATE
        )
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

        # 2. Hậu kiểm tác động Refit (chỉ tính sau khi toàn bộ cấu hình đã khóa từ Validation)
        if algo == DUMMY_NAME:
            train70_test_f1 = np.nan
            delta_refit_f1 = np.nan
        else:
            p70, _ = fit_pipeline(estimator, feature, X_tr, y_tr, params=params)
            pred70 = np.asarray(p70.predict(X_test))
            train70_test_f1 = float(f1_score(y_test, pred70, pos_label=1, zero_division=0))
            delta_refit_f1 = float(test_scores["F1"] - train70_test_f1)

        test_rows.append({
            "Algorithm": algo,
            "Group": group,
            "Scope": scope,
            "Feature": feature,
            "Stage": "Refit_TrainVal_Test",
            "Split": "Test",
            "Hyperparameters": hp_json,
            "Accuracy": test_scores["Accuracy"],
            "Precision": test_scores["Precision"],
            "Recall": test_scores["Recall"],
            "F1": test_scores["F1"],
            "Macro_F1": test_scores["Macro_F1"],
            "ROC_AUC": test_scores["ROC_AUC"],
            "PR_AUC": test_scores["PR_AUC"],
            "LogLoss": test_scores["LogLoss"],
            "Brier": test_scores["Brier"],
            "Acc_CI_low": acc_low,
            "Acc_CI_high": acc_high,
            "F1_CI_low": f1_low,
            "F1_CI_high": f1_high,
            "Val_F1": val_f1,
            "Train70_Test_F1": train70_test_f1,
            "Delta_Refit_F1": delta_refit_f1,
            "Train_Time_s": train_time_s,
            "Infer_Time_s": test_scores["Infer_Time_s"],
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        })

        # 3. Phân rã hiệu năng theo 3 miền Amazon / IMDb / Yelp
        for dom in DOMAINS:
            mask = domains == dom
            dom_scores = compute_metrics(y_test[mask], y_pred[mask])
            domain_rows.append({
                "Algorithm": algo,
                "Feature": feature,
                "Hyperparameters": hp_json,
                "Split": "Test",
                "Domain": dom,
                "N_Samples": int(mask.sum()),
                "Accuracy": dom_scores["Accuracy"],
                "Precision": dom_scores["Precision"],
                "Recall": dom_scores["Recall"],
                "F1": dom_scores["F1"],
                "Macro_F1": dom_scores["Macro_F1"],
            })

        # 4. Ghi nhận toàn bộ lỗi dự đoán trên tập Test
        err_idx = np.where(y_test != y_pred)[0]
        for idx in err_idx:
            act = int(y_test[idx])
            pred = int(y_pred[idx])
            err_kind = "FP" if (act == 0 and pred == 1) else "FN"
            err_cat = categorize_sentiment_error(raw_texts[idx], clean_texts[idx], act, pred)
            error_rows.append({
                "Algorithm": algo,
                "Feature": feature,
                "Hyperparameters": hp_json,
                "Split": "Test",
                "Domain": domains[idx],
                "Text": raw_texts[idx],
                "Clean_Text": clean_texts[idx],
                "Actual": "Positive" if act == 1 else "Negative",
                "Predicted": "Positive" if pred == 1 else "Negative",
                "Error_Kind": err_kind,
                "Error_Category": err_cat,
            })

    final_test_df = (
        pd.DataFrame(test_rows)
        .sort_values(["F1", "Macro_F1", "Accuracy"], ascending=[False, False, False], kind="stable")
        .reset_index(drop=True)
    )
    final_test_df.insert(0, "Rank", np.arange(1, len(final_test_df) + 1))

    domain_df = pd.DataFrame(domain_rows)
    error_df = pd.DataFrame(error_rows)
    return final_test_df, domain_df, error_df, test_predictions, test_scores_map


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    """Hiệu chỉnh Holm-Bonferroni cho tập các p-value."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted.tolist()


def _mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> tuple[float, float, int, int]:
    """Kiểm định McNemar (exact binomial khi b+c < 25, chi2 hiệu chỉnh liên tục khi >= 25)."""
    corr_a = pred_a == y_true
    corr_b = pred_b == y_true
    b = int(np.sum(corr_a & ~corr_b))
    c = int(np.sum(~corr_a & corr_b))
    total = b + c
    if total == 0:
        return 0.0, 1.0, b, c
    if total < 25:
        p_val = float(binomtest(min(b, c), total, 0.5).pvalue)
        stat = float(abs(b - c))
    else:
        stat = float((abs(b - c) - 1.0) ** 2 / total)
        p_val = float(chi2.sf(stat, df=1))
    return stat, p_val, b, c


def compute_statistical_tests(
    final_test_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_predictions: dict[tuple[str, str], np.ndarray],
) -> pd.DataFrame:
    """Chạy kiểm định Wilcoxon (TF-IDF vs BoW) và McNemar (hiệu chỉnh Holm) trên tập Test."""
    rows: list[dict[str, Any]] = []
    tuned = final_test_df[final_test_df["Algorithm"] != DUMMY_NAME].copy()

    # 1. Wilcoxon signed-rank trên 14 cặp thuật toán (TF-IDF - BoW)
    for metric in ["F1", "ROC_AUC"]:
        piv = tuned.pivot(index="Algorithm", columns="Feature", values=metric)
        if "BoW" not in piv.columns or "TF-IDF" not in piv.columns:
            continue
        valid = piv[["BoW", "TF-IDF"]].dropna()
        diffs = (valid["TF-IDF"] - valid["BoW"]).to_numpy(dtype=float)
        nonzero = diffs[np.abs(diffs) > 1e-12]
        if len(nonzero) >= 1:
            w_res = wilcoxon(nonzero)
            stat = float(w_res.statistic)
            p_val = float(w_res.pvalue)
        else:
            stat = 0.0
            p_val = 1.0
        rows.append({
            "Test_Type": "Wilcoxon",
            "Comparison": f"TF-IDF vs BoW ({metric}, n={len(valid)} cặp)",
            "Metric": metric,
            "Statistic": stat,
            "Delta_Or_Diff": float(np.mean(diffs)) if len(diffs) else np.nan,
            "B_A_Only": np.nan,
            "C_B_Only": np.nan,
            "P_Value": p_val,
            "P_Holm": p_val,
            "Significant_005": bool(p_val < 0.05),
        })

    # 2. McNemar cho 4 cặp tiêu biểu + hiệu chỉnh Holm
    y_true = test_df["label"].astype(int).to_numpy()
    ranked = tuned.sort_values("Rank", ascending=True).reset_index(drop=True)
    pairs: list[tuple[str, tuple[str, str], tuple[str, str]]] = []
    seen: set[tuple[tuple[str, str], tuple[str, str]]] = set()

    def _add_pair(label: str, key_a: tuple[str, str], key_b: tuple[str, str]) -> None:
        if key_a == key_b:
            return
        if key_a not in test_predictions or key_b not in test_predictions:
            return
        canonical = (min(key_a, key_b), max(key_a, key_b))
        if canonical in seen:
            return
        seen.add(canonical)
        pairs.append((label, key_a, key_b))

    if len(ranked) >= 2:
        k1 = (ranked.iloc[0]["Algorithm"], ranked.iloc[0]["Feature"])
        k2 = (ranked.iloc[1]["Algorithm"], ranked.iloc[1]["Feature"])
        _add_pair(f"#{ranked.iloc[0]['Rank']} {k1[0]} ({k1[1]}) vs #{ranked.iloc[1]['Rank']} {k2[0]} ({k2[1]})", k1, k2)

        core_single = ranked[
            (ranked["Group"] == "Single ML")
            & (ranked.get("Scope", pd.Series(["Lab03 Core"] * len(ranked), index=ranked.index)) == "Lab03 Core")
        ]
        if not core_single.empty:
            kc = (core_single.iloc[0]["Algorithm"], core_single.iloc[0]["Feature"])
            if kc != k1:
                _add_pair(f"{k1[0]} ({k1[1]}) vs Best Lab03 Core {kc[0]} ({kc[1]})", k1, kc)
            elif len(ranked) >= 3:
                k3 = (ranked.iloc[2]["Algorithm"], ranked.iloc[2]["Feature"])
                _add_pair(f"{k1[0]} ({k1[1]}) vs #{ranked.iloc[2]['Rank']} {k3[0]} ({k3[1]})", k1, k3)

        opp_feat = "TF-IDF" if k1[1] == "BoW" else "BoW"
        _add_pair(f"{k1[0]} ({k1[1]}) vs {k1[0]} ({opp_feat})", k1, (k1[0], opp_feat))

    if ("Stacking", "BoW") in test_predictions and ("Stacking", "TF-IDF") in test_predictions:
        _add_pair("Stacking (BoW) vs Stacking (TF-IDF)", ("Stacking", "BoW"), ("Stacking", "TF-IDF"))

    mcnemar_raw: list[dict[str, Any]] = []
    for label, ka, kb in pairs:
        stat, p_val, b_cnt, c_cnt = _mcnemar_test(y_true, test_predictions[ka], test_predictions[kb])
        mcnemar_raw.append({
            "Test_Type": "McNemar",
            "Comparison": label,
            "Metric": "Accuracy_Paired",
            "Statistic": stat,
            "Delta_Or_Diff": float(b_cnt - c_cnt),
            "B_A_Only": b_cnt,
            "C_B_Only": c_cnt,
            "P_Value": p_val,
        })

    p_holms = _holm_bonferroni([r["P_Value"] for r in mcnemar_raw])
    for r, ph in zip(mcnemar_raw, p_holms):
        r["P_Holm"] = ph
        r["Significant_005"] = bool(ph < 0.05)
        rows.append(r)

    return pd.DataFrame(rows)


def build_all_experiments_summary(
    tuning_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    final_test_df: pd.DataFrame,
) -> pd.DataFrame:
    """Tổng hợp đủ 85 lượt thử nghiệm: Baseline_Val (28) + Tuned_Val (28) + Refit_TrainVal_Test (29)."""
    cols = [
        "Algorithm",
        "Group",
        "Scope",
        "Feature",
        "Stage",
        "Split",
        "Hyperparameters",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Macro_F1",
        "ROC_AUC",
        "PR_AUC",
        "LogLoss",
        "Brier",
        "Train_Time_s",
        "Infer_Time_s",
    ]

    baseline_val = tuning_df.loc[tuning_df["Is_Default"].astype(bool)].copy()
    baseline_val["Stage"] = "Baseline_Val"
    baseline_val["Split"] = "Validation"
    if "Scope" not in baseline_val.columns:
        baseline_val["Scope"] = baseline_val["Algorithm"].map(get_model_scope)
    baseline_part = baseline_val[cols]

    lookup = tuning_df.set_index(["Algorithm", "Feature", "Candidate_ID"])[
        ["PR_AUC", "LogLoss", "Brier", "Train_Time_s", "Infer_Time_s"]
    ]
    tuned_rows: list[dict[str, Any]] = []
    for row in selected_df.itertuples(index=False):
        t_info = lookup.loc[(row.Algorithm, row.Feature, int(row.Candidate_ID))]
        scope_val = row.Scope if hasattr(row, "Scope") else get_model_scope(row.Algorithm)
        tuned_rows.append({
            "Algorithm": row.Algorithm,
            "Group": row.Group,
            "Scope": scope_val,
            "Feature": row.Feature,
            "Stage": "Tuned_Val",
            "Split": "Validation",
            "Hyperparameters": row.Hyperparameters,
            "Accuracy": float(row.Val_Accuracy),
            "Precision": float(row.Val_Precision),
            "Recall": float(row.Val_Recall),
            "F1": float(row.Val_F1),
            "Macro_F1": float(row.Val_Macro_F1),
            "ROC_AUC": float(row.Val_ROC_AUC) if pd.notna(row.Val_ROC_AUC) else np.nan,
            "PR_AUC": float(t_info["PR_AUC"]) if pd.notna(t_info["PR_AUC"]) else np.nan,
            "LogLoss": float(t_info["LogLoss"]) if pd.notna(t_info["LogLoss"]) else np.nan,
            "Brier": float(t_info["Brier"]) if pd.notna(t_info["Brier"]) else np.nan,
            "Train_Time_s": float(t_info["Train_Time_s"]),
            "Infer_Time_s": float(t_info["Infer_Time_s"]),
        })
    tuned_part = pd.DataFrame(tuned_rows, columns=cols)

    test_part = final_test_df.copy()
    if "Scope" not in test_part.columns:
        test_part["Scope"] = test_part["Algorithm"].map(get_model_scope)
    test_part = test_part[cols]
    return pd.concat([baseline_part, tuned_part, test_part], ignore_index=True)


def run_full_modeling_pipeline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    results_dir: str | Path,
    figures_dir: str | Path,
    show: bool = False,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Chạy trọn vẹn quy trình tuning, 5-fold CV, refit 85%, Test, kiểm định thống kê & biểu đồ."""
    from .visualization import generate_all_modeling_figures

    res_dir = Path(results_dir)
    fig_dir = Path(figures_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    X_train = train_df["clean_text"]
    y_train = train_df["label"].astype(int)
    X_val = val_df["clean_text"]
    y_val = val_df["label"].astype(int)

    # 1. Tuning trên tập Validation (không đụng tới Test)
    tuning_df = tune_hyperparameters(X_train, y_train, X_val, y_val)
    selected_df = select_best_configs(tuning_df)
    depth_df = build_decision_tree_depth_df(tuning_df)
    cv_df = compute_cv_stability(train_df, val_df, selected_df, n_splits=5)

    # 2. Refit Train + Validation (85%) & đánh giá một lần trên Test
    final_test_df, domain_df, error_df, test_predictions, test_scores_map = evaluate_on_test(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        selected_df=selected_df,
        n_boot=n_boot,
    )
    stat_tests_df = compute_statistical_tests(final_test_df, test_df, test_predictions)
    summary_df = build_all_experiments_summary(tuning_df, selected_df, final_test_df)

    # 3. Xuất toàn bộ 9 bảng kết quả CSV giai đoạn mô hình
    tuning_df.to_csv(res_dir / "tuning_val_results.csv", index=False)
    selected_df.to_csv(res_dir / "selected_configs.csv", index=False)
    depth_df.to_csv(res_dir / "decision_tree_depth.csv", index=False)
    cv_df.to_csv(res_dir / "cv_stability_results.csv", index=False)
    final_test_df.to_csv(res_dir / "final_test_results.csv", index=False)
    stat_tests_df.to_csv(res_dir / "statistical_tests.csv", index=False)
    summary_df.to_csv(res_dir / "all_experiments_summary.csv", index=False)
    domain_df.to_csv(res_dir / "domain_breakdown_test.csv", index=False)
    error_df.to_csv(res_dir / "error_analysis_test.csv", index=False)

    # 4. Sinh toàn bộ biểu đồ fig07..fig15
    figure_paths = generate_all_modeling_figures(
        tuning_df=tuning_df,
        selected_df=selected_df,
        depth_df=depth_df,
        final_test_df=final_test_df,
        domain_df=domain_df,
        error_df=error_df,
        test_df=test_df,
        test_predictions=test_predictions,
        test_scores_map=test_scores_map,
        figures_dir=fig_dir,
        show=show,
    )

    return {
        "tuning_df": tuning_df,
        "selected_df": selected_df,
        "depth_df": depth_df,
        "cv_df": cv_df,
        "final_test_df": final_test_df,
        "stat_tests_df": stat_tests_df,
        "summary_df": summary_df,
        "domain_df": domain_df,
        "error_df": error_df,
        "test_predictions": test_predictions,
        "test_scores_map": test_scores_map,
        "figure_paths": figure_paths,
    }
