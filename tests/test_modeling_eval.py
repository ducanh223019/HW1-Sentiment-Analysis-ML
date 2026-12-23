"""Kiểm thử độc lập cho kiến trúc hai tầng (9 Lab03 Core + 5 Mở rộng), tuning, CV, refit, kiểm định & schemas.

Sinh viên thực hiện: Lê Nguyễn Đức Anh — MSSV: 2451060001.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import SENTIMENT_KEEP_WORDS  # noqa: E402
from src.evaluation import (  # noqa: E402
    bootstrap_ci,
    build_all_experiments_summary,
    build_decision_tree_depth_df,
    compute_cv_stability,
    compute_statistical_tests,
    evaluate_on_test,
    get_prediction_proba,
    get_prediction_scores,
    predict_and_evaluate,
    select_best_configs,
    train_and_evaluate,
    tune_hyperparameters,
)
from src.modeling import (  # noqa: E402
    DUMMY_NAME,
    FEATURES,
    MODEL_GROUPS,
    MODEL_SCOPES,
    PARAM_GRIDS,
    build_pipeline,
    get_candidates,
    get_dummy_model,
    get_ensemble_models,
    get_model_scope,
    get_models,
    get_single_models,
    get_vectorizer,
)

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

EXPECTED_CORE = {
    "Naive Bayes",
    "Logistic Regression",
    "KNN",
    "SVM",
    "Decision Tree",
    "Random Forest",
    "Hard Voting",
    "Bagging",
    "AdaBoost",
}
EXPECTED_EXTENDED = {
    "Complement NB",
    "RBF SVM",
    "Extra Trees",
    "Soft Voting",
    "Stacking",
}
EXPECTED_ALGOS = list(MODEL_GROUPS.keys())


# ---------------------------------------------------------------------------
# 1. Kiến trúc 2 tầng (9 Lab03 Core + 5 Mở rộng) & Default-First trong PARAM_GRIDS
# ---------------------------------------------------------------------------


def test_two_tier_scope_and_default_first_grids() -> None:
    models = get_models()
    single = get_single_models()
    ensemble = get_ensemble_models()

    assert len(single) == 7
    assert len(ensemble) == 7
    assert len(models) == 14
    assert {k for k, v in MODEL_SCOPES.items() if v == "Lab03 Core"} == EXPECTED_CORE
    assert {k for k, v in MODEL_SCOPES.items() if v == "Mở rộng"} == EXPECTED_EXTENDED
    assert get_model_scope(DUMMY_NAME) == "Baseline"

    dummy = get_dummy_model()
    assert isinstance(dummy, DummyClassifier)
    assert dummy.get_params()["strategy"] == "most_frequent"

    total_candidates = 0
    for name, model in models.items():
        candidates = get_candidates(name)
        assert len(candidates) >= 3
        total_candidates += len(candidates)

        expected_first = {k: v[0] for k, v in PARAM_GRIDS[name].items()}
        assert candidates[0] == expected_first
        model_params = model.get_params()
        for k, v in candidates[0].items():
            assert model_params[k] == v, f"{name}: default param {k}={model_params[k]} != {v}"

        for params in candidates:
            clone(model).set_params(**params)

    # Tổng 71 candidates x 2 features = 142 dòng tuning
    assert total_candidates == 71
    assert total_candidates * len(FEATURES) == 142


# ---------------------------------------------------------------------------
# 2. Vectorizer có kiểm soát & Cô lập Pipeline Vocabulary
# ---------------------------------------------------------------------------


def test_controlled_vectorizer_and_pipeline_vocab_isolation() -> None:
    vec_bow = get_vectorizer("BoW")
    vec_tfidf = get_vectorizer("TF-IDF")
    assert isinstance(vec_bow, CountVectorizer)
    assert isinstance(vec_tfidf, TfidfVectorizer)

    for key, val in [
        ("ngram_range", (1, 2)),
        ("min_df", 1),
        ("lowercase", True),
        ("token_pattern", r"(?u)\b\w+\b"),
    ]:
        assert vec_bow.get_params()[key] == val
        assert vec_tfidf.get_params()[key] == val

    with pytest.raises(ValueError):
        get_vectorizer("Word2Vec")

    models = get_models()
    pipeline, _ = train_and_evaluate(
        models["Naive Bayes"],
        "TF-IDF",
        ["great phone battery", "terrible slow product", "nice screen quality", "awful broken item"],
        [1, 0, 1, 0],
        ["validationonlytoken good"],
        [1],
    )
    vec = pipeline.named_steps["vectorizer"]
    vocab_before = vec.vocabulary_.copy()
    idf_before = vec.idf_.copy()

    predict_and_evaluate(pipeline, ["testonlytoken bad"], [0])
    assert vec.vocabulary_ == vocab_before
    assert np.allclose(vec.idf_, idf_before)
    assert "validationonlytoken" not in vec.vocabulary_
    assert "testonlytoken" not in vec.vocabulary_

    hv_pipe = build_pipeline("BoW", models["Hard Voting"], '{"lr__C": 3.0, "svm__C": 0.1}')
    assert hv_pipe.get_params()["classifier__lr__C"] == 3.0
    assert hv_pipe.get_params()["classifier__svm__C"] == 0.1

    sv_pipe = build_pipeline("BoW", models["Soft Voting"], '{"weights": [2.0, 1.5, 1.5, 1.5, 1.0]}')
    assert sv_pipe.get_params()["classifier__weights"] == [2.0, 1.5, 1.5, 1.5, 1.0]


# ---------------------------------------------------------------------------
# 3. Chống rò rỉ khi chọn siêu tham số (Validation-only & Tie-break)
# ---------------------------------------------------------------------------


def test_select_best_configs_validation_only_and_tiebreak() -> None:
    with pytest.raises(ValueError):
        select_best_configs(pd.DataFrame())

    with pytest.raises(ValueError):
        select_best_configs(pd.DataFrame({"Split": ["Test"], "Algorithm": ["SVM"], "Feature": ["BoW"]}))

    rows = pd.DataFrame([
        ("Naive Bayes", "Single ML", "Lab03 Core", "BoW", "Validation", 0, True, '{"alpha": 1.0}', 0.80, 0.80, 0.80, 0.80, 0.80, 0.85),
        ("Naive Bayes", "Single ML", "Lab03 Core", "BoW", "Validation", 1, False, '{"alpha": 0.5}', 0.82, 0.82, 0.82, 0.84, 0.82, 0.86),
        ("Naive Bayes", "Single ML", "Lab03 Core", "TF-IDF", "Validation", 0, True, '{"alpha": 1.0}', 0.85, 0.85, 0.85, 0.85, 0.84, 0.88),
        ("Naive Bayes", "Single ML", "Lab03 Core", "TF-IDF", "Validation", 2, False, '{"alpha": 0.1}', 0.85, 0.85, 0.85, 0.85, 0.86, 0.89),
        ("KNN", "Single ML", "Lab03 Core", "BoW", "Validation", 0, True, '{"n_neighbors": 5}', 0.75, 0.75, 0.75, 0.75, 0.75, 0.80),
        ("KNN", "Single ML", "Lab03 Core", "BoW", "Validation", 1, False, '{"n_neighbors": 3}', 0.75, 0.75, 0.75, 0.75, 0.75, 0.81),
        (DUMMY_NAME, "Baseline", "Baseline", "TF-IDF", "Validation", 0, True, '{"strategy": "most_frequent"}', 0.99, 0.99, 0.99, 0.99, 0.99, 0.50),
    ], columns=[
        "Algorithm", "Group", "Scope", "Feature", "Split", "Candidate_ID", "Is_Default",
        "Hyperparameters", "Accuracy", "Precision", "Recall", "F1", "Macro_F1", "ROC_AUC",
    ])

    best = select_best_configs(rows)
    selected = {(r.Algorithm, r.Feature): r.Candidate_ID for r in best.itertuples(index=False)}
    assert selected == {
        ("Naive Bayes", "BoW"): 1,
        ("Naive Bayes", "TF-IDF"): 2,
        ("KNN", "BoW"): 0,
    }
    assert best.loc[(best["Algorithm"] == "Naive Bayes") & (best["Feature"] == "BoW"), "Delta_Default_F1"].iloc[0] == pytest.approx(0.04)


# ---------------------------------------------------------------------------
# 4. Quy tắc ROC_AUC, PR_AUC, LogLoss, Brier & Bootstrap CI 0/0
# ---------------------------------------------------------------------------


def test_metric_rules_dummy_and_bootstrap_ci_edge_cases() -> None:
    X_tr = ["good great love", "bad awful hate", "nice wonderful", "terrible poor", "amazing best", "worst boring"] * 2
    y_tr = [1, 0, 1, 0, 1, 0] * 2
    X_te = ["great love", "awful boring", "good nice", "bad poor"]
    y_te = [1, 0, 1, 0]

    models = get_models()

    # LinearSVC: có ROC_AUC/PR_AUC nhưng không có predict_proba -> LogLoss/Brier = NaN
    svm_pipe, svm_scores = train_and_evaluate(models["SVM"], "TF-IDF", X_tr, y_tr, X_te, y_te)
    assert get_prediction_proba(svm_pipe, X_te) is None
    assert get_prediction_scores(svm_pipe, X_te) is not None
    assert np.isfinite(svm_scores["ROC_AUC"]) and np.isfinite(svm_scores["PR_AUC"])
    assert np.isnan(svm_scores["LogLoss"]) and np.isnan(svm_scores["Brier"])

    # Hard Voting: không có score lẫn proba -> cả 4 chỉ số xếp hạng/xác suất = NaN
    hv_pipe, hv_scores = train_and_evaluate(models["Hard Voting"], "TF-IDF", X_tr, y_tr, X_te, y_te)
    assert get_prediction_scores(hv_pipe, X_te) is None
    assert get_prediction_proba(hv_pipe, X_te) is None
    for m in ["ROC_AUC", "PR_AUC", "LogLoss", "Brier"]:
        assert np.isnan(hv_scores[m])

    # Complement NB: có đầy đủ ROC_AUC, PR_AUC, LogLoss, Brier
    _, cnb_scores = train_and_evaluate(models["Complement NB"], "BoW", X_tr, y_tr, X_te, y_te)
    for m in ["ROC_AUC", "PR_AUC", "LogLoss", "Brier"]:
        assert np.isfinite(cnb_scores[m])

    # Dummy baseline -> ROC_AUC = 0.5
    _, dummy_scores = train_and_evaluate(get_dummy_model(), "TF-IDF", X_tr, y_tr, X_te, y_te)
    assert dummy_scores["ROC_AUC"] == pytest.approx(0.5)

    acc_l, acc_h, f1_l, f1_h = bootstrap_ci(np.zeros(10, dtype=int), np.zeros(10, dtype=int), n_boot=50)
    assert acc_l == 1.0 and acc_h == 1.0 and f1_l == 0.0 and f1_h == 0.0
    assert all(np.isnan(v) for v in bootstrap_ci(np.array([], dtype=int), np.array([], dtype=int), n_boot=10))


# ---------------------------------------------------------------------------
# 5. Chạy thử pipeline nhỏ gồm cả Decision Tree depth curve, Stacking & CV
# ---------------------------------------------------------------------------


def _make_synthetic_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pos_texts = [
        "excellent phone great battery",
        "amazing food delicious service",
        "wonderful movie brilliant acting",
        "love this product very good",
        "fantastic restaurant friendly staff",
        "best film ever highly recommend",
    ]
    neg_texts = [
        "terrible phone broken screen",
        "awful food cold terrible service",
        "boring movie bad acting",
        "hate this product very bad",
        "worst restaurant rude staff",
        "poor film waste of time",
    ]
    domains = ["Amazon", "Yelp", "IMDb"]

    def _build_df(repeat: int, prefix: str) -> pd.DataFrame:
        rows = []
        for r in range(repeat):
            for i in range(6):
                dom = domains[i % 3]
                rows.append({
                    "text": f"{pos_texts[i]} {prefix}{r}",
                    "clean_text": f"{pos_texts[i]} {prefix}{r}",
                    "label": 1,
                    "source": dom,
                    "leak_group": f"pos_{dom}_{prefix}_{r}_{i}",
                })
                rows.append({
                    "text": f"{neg_texts[i]} {prefix}{r}",
                    "clean_text": f"{neg_texts[i]} {prefix}{r}",
                    "label": 0,
                    "source": dom,
                    "leak_group": f"neg_{dom}_{prefix}_{r}_{i}",
                })
        return pd.DataFrame(rows)

    return _build_df(3, "tr"), _build_df(1, "va"), _build_df(1, "te")


def test_depth_curve_cv_and_synthetic_refit() -> None:
    train_df, val_df, test_df = _make_synthetic_splits()
    all_models = get_models()
    subset_models = {
        "Naive Bayes": all_models["Naive Bayes"],
        "Complement NB": all_models["Complement NB"],
        "Decision Tree": all_models["Decision Tree"],
        "Hard Voting": all_models["Hard Voting"],
    }

    tuning_df = tune_hyperparameters(
        train_df["clean_text"],
        train_df["label"],
        val_df["clean_text"],
        val_df["label"],
        models=subset_models,
    )
    assert len(tuning_df) == (4 + 4 + 5 + 6) * 2

    depth_df = build_decision_tree_depth_df(tuning_df)
    assert len(depth_df) == 10
    assert list(depth_df["Max_Depth"]) == ["5", "10", "20", "40", "None"] * 2
    assert np.allclose(depth_df["Generalization_Gap"], depth_df["Train_F1"] - depth_df["Val_F1"])

    selected_df = select_best_configs(tuning_df)
    assert len(selected_df) == 8

    cv_df = compute_cv_stability(train_df, val_df, selected_df, models=subset_models, n_splits=3)
    assert len(cv_df) == 8

    final_test_df, domain_df, error_df, test_preds, test_scores_map = evaluate_on_test(
        train_df, val_df, test_df, selected_df, models=subset_models, n_boot=20
    )
    assert len(final_test_df) == 9
    assert len(domain_df) == 27
    assert len(test_preds) == 9
    assert len(test_scores_map) == 9
    assert len(error_df) == int((final_test_df["FP"] + final_test_df["FN"]).sum())

    stat_df = compute_statistical_tests(final_test_df, test_df, test_preds)
    assert not stat_df.empty
    assert set(stat_df["Test_Type"]).issubset({"Wilcoxon", "McNemar"})

    summary_df = build_all_experiments_summary(tuning_df, selected_df, final_test_df)
    assert len(summary_df) == 8 + 8 + 9


# ---------------------------------------------------------------------------
# 6. Kiểm tra toàn bộ 11 CSV và 15 biểu đồ PNG đã xuất trong workspace
# ---------------------------------------------------------------------------


def test_all_11_committed_csvs_and_15_figures() -> None:
    expected_schemas: dict[str, tuple[list[str], int | None]] = {
        "data_statistics.csv": (
            ["Split", "Total", "Negative", "Positive", "Amazon", "IMDb", "Yelp"],
            5,
        ),
        "preprocessing_ablation.csv": (
            [
                "Preprocessing", "Feature", "Algorithm", "Hyperparameters", "Split",
                "Accuracy", "Precision", "Recall", "F1", "Macro_F1", "Vocab_Size", "Empty_Val_Docs",
            ],
            36,
        ),
        "tuning_val_results.csv": (
            [
                "Algorithm", "Group", "Scope", "Feature", "Stage", "Split", "Candidate_ID", "Is_Default",
                "Hyperparameters", "Accuracy", "Precision", "Recall", "F1", "Macro_F1",
                "ROC_AUC", "PR_AUC", "LogLoss", "Brier", "Train_F1", "Train_Time_s", "Infer_Time_s",
            ],
            142,
        ),
        "selected_configs.csv": (
            [
                "Algorithm", "Group", "Scope", "Feature", "Split", "Candidate_ID", "Is_Default",
                "Hyperparameters", "Default_Val_F1", "Val_Accuracy", "Val_Precision",
                "Val_Recall", "Val_F1", "Val_Macro_F1", "Val_ROC_AUC", "Delta_Default_F1",
            ],
            28,
        ),
        "decision_tree_depth.csv": (
            [
                "Algorithm", "Feature", "Max_Depth", "Hyperparameters", "Split",
                "Train_F1", "Val_F1", "Generalization_Gap",
            ],
            10,
        ),
        "cv_stability_results.csv": (
            [
                "Algorithm", "Group", "Scope", "Feature", "Hyperparameters", "CV_Folds",
                "CV_Accuracy_mean", "CV_Accuracy_std", "CV_F1_mean", "CV_F1_std",
                "CV_ROC_AUC_mean", "CV_ROC_AUC_std",
            ],
            28,
        ),
        "final_test_results.csv": (
            [
                "Rank", "Algorithm", "Group", "Scope", "Feature", "Stage", "Split", "Hyperparameters",
                "Accuracy", "Precision", "Recall", "F1", "Macro_F1", "ROC_AUC", "PR_AUC", "LogLoss", "Brier",
                "Acc_CI_low", "Acc_CI_high", "F1_CI_low", "F1_CI_high",
                "Val_F1", "Train70_Test_F1", "Delta_Refit_F1",
                "Train_Time_s", "Infer_Time_s", "TN", "FP", "FN", "TP",
            ],
            29,
        ),
        "statistical_tests.csv": (
            [
                "Test_Type", "Comparison", "Metric", "Statistic", "Delta_Or_Diff",
                "B_A_Only", "C_B_Only", "P_Value", "P_Holm", "Significant_005",
            ],
            5,
        ),
        "all_experiments_summary.csv": (
            [
                "Algorithm", "Group", "Scope", "Feature", "Stage", "Split", "Hyperparameters",
                "Accuracy", "Precision", "Recall", "F1", "Macro_F1", "ROC_AUC", "PR_AUC", "LogLoss", "Brier",
                "Train_Time_s", "Infer_Time_s",
            ],
            85,
        ),
        "domain_breakdown_test.csv": (
            [
                "Algorithm", "Feature", "Hyperparameters", "Split", "Domain",
                "N_Samples", "Accuracy", "Precision", "Recall", "F1", "Macro_F1",
            ],
            87,
        ),
        "error_analysis_test.csv": (
            [
                "Algorithm", "Feature", "Hyperparameters", "Split", "Domain",
                "Text", "Clean_Text", "Actual", "Predicted", "Error_Kind", "Error_Category",
            ],
            None,
        ),
    }

    loaded: dict[str, pd.DataFrame] = {}
    for fname, (cols, expected_len) in expected_schemas.items():
        fpath = RESULTS_DIR / fname
        assert fpath.exists(), f"Thiếu CSV: {fname}"
        df = pd.read_csv(fpath, na_filter=False) if fname == "decision_tree_depth.csv" else pd.read_csv(fpath)
        assert list(df.columns) == cols, f"Sai schema tại {fname}: {list(df.columns)}"
        if expected_len is not None:
            assert len(df) == expected_len, f"Sai số dòng tại {fname}: {len(df)} != {expected_len}"
        else:
            assert len(df) > 0
        loaded[fname] = df

    final_df = loaded["final_test_results.csv"]
    assert list(final_df["Rank"]) == list(range(1, 30))
    assert set(final_df["Algorithm"]) == set(EXPECTED_ALGOS) | {DUMMY_NAME}
    assert (final_df[["TN", "FP", "FN", "TP"]].sum(axis=1) == 443).all()

    sorted_check = final_df.sort_values(["F1", "Macro_F1", "Accuracy"], ascending=[False, False, False], kind="stable")
    assert sorted_check["Rank"].tolist() == list(range(1, 30))

    # Hard Voting: ROC_AUC/PR_AUC/LogLoss/Brier đều NaN
    hv_rows = final_df[final_df["Algorithm"] == "Hard Voting"]
    for col in ["ROC_AUC", "PR_AUC", "LogLoss", "Brier"]:
        assert hv_rows[col].isna().all()

    # LinearSVC: có ROC_AUC/PR_AUC, không có LogLoss/Brier
    svm_rows = final_df[final_df["Algorithm"] == "SVM"]
    assert np.isfinite(svm_rows[["ROC_AUC", "PR_AUC"]]).all().all()
    assert svm_rows[["LogLoss", "Brier"]].isna().all().all()

    # Các mô hình còn lại (kể cả Dummy): ROC_AUC, PR_AUC, LogLoss, Brier hữu hạn
    prob_rows = final_df[~final_df["Algorithm"].isin(["Hard Voting", "SVM"])]
    assert np.isfinite(prob_rows[["ROC_AUC", "PR_AUC", "LogLoss", "Brier"]]).all().all()

    dummy_row = final_df[final_df["Algorithm"] == DUMMY_NAME].iloc[0]
    assert dummy_row["ROC_AUC"] == pytest.approx(0.5)
    assert pd.isna(dummy_row["Val_F1"])
    assert pd.isna(dummy_row["Train70_Test_F1"])
    assert pd.isna(dummy_row["Delta_Refit_F1"])

    tuned_rows = final_df[final_df["Algorithm"] != DUMMY_NAME]
    assert np.allclose(tuned_rows["Delta_Refit_F1"], tuned_rows["F1"] - tuned_rows["Train70_Test_F1"])
    for hp_str in final_df["Hyperparameters"]:
        assert isinstance(json.loads(hp_str), dict)

    err_df = loaded["error_analysis_test.csv"]
    assert len(err_df) == int((final_df["FP"] + final_df["FN"]).sum())

    dom_df = loaded["domain_breakdown_test.csv"]
    assert (dom_df.groupby(["Algorithm", "Feature"])["N_Samples"].sum() == 443).all()

    # Đủ 15 biểu đồ PNG không rỗng (fig01..fig15)
    expected_figs = [
        "fig01_eda_overview.png",
        "fig02_surface_signals.png",
        "fig03_log_odds_ngrams.png",
        "fig04_top_terms_sentiment.png",
        "fig05_zipf_and_domain_overlap.png",
        "fig06_preprocessing_ablation.png",
        "fig07_tuning_default_vs_tuned.png",
        "fig08_decision_tree_overfitting.png",
        "fig09_test_model_ranking.png",
        "fig10_test_bow_vs_tfidf.png",
        "fig11_test_confusion_matrices.png",
        "fig12_refit_and_time_tradeoff.png",
        "fig13_domain_breakdown.png",
        "fig14_error_analysis_dashboard.png",
        "fig15_roc_pr_curves.png",
    ]
    for fig_name in expected_figs:
        fpath = FIGURES_DIR / fig_name
        assert fpath.exists(), f"Thiếu hình: {fig_name}"
        assert fpath.stat().st_size > 10_000, f"Hình rỗng hoặc quá nhỏ: {fig_name}"

    for py_file in (PROJECT_ROOT / "src").glob("*.py"):
        txt = py_file.read_text(encoding="utf-8").lower()
        assert "2451062013" not in txt
        assert "huy hoang" not in txt
        assert "huy hoàng" not in txt


def test_notebook_and_readme_prose_invariants() -> None:
    nb_path = PROJECT_ROOT / "HW1_2451060001_LeNguyenDucAnh.ipynb"
    readme_path = PROJECT_ROOT / "README.md"
    assert nb_path.exists() and readme_path.exists()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    md_text = "\n\n".join("".join(c.get("source", [])) for c in nb["cells"] if c["cell_type"] == "markdown")
    all_nb_source = "\n\n".join("".join(c.get("source", [])) for c in nb["cells"])
    readme_text = readme_path.read_text(encoding="utf-8")

    # 1. Mốc số liệu đồng bộ trong notebook (chống hồi quy)
    assert len(SENTIMENT_KEEP_WORDS) == 37
    assert "37 từ" in md_text
    assert "40 từ" not in md_text and "40 từ" not in readme_text

    for expected_token in [
        "0,8368",
        "0,8349",
        "0,8329",
        "0,8290",
        "0,8464",
        "0,8183",
        "0,7947",
        "25/28",
        "0,5830",
        "0,5879",
        "14,18%",
        "19,01%",
        "23,05%",
        "26,51%",
        "623/762",
    ]:
        assert expected_token in md_text, f"Thiếu mốc số đồng bộ trong notebook: {expected_token}"

    # 2. Văn phong lịch sự 'em' (không dùng 'mình'), không nhắc repo tham chiếu hay MSSV cũ trong .ipynb
    assert not re.search(r"\bmình\b", all_nb_source, flags=re.I), "Còn từ 'mình' trong notebook"
    assert re.search(r"\bem\b", md_text, flags=re.I), "Thiếu đại từ 'em' trong notebook"
    assert "HW01-MLClass" not in all_nb_source, "Không nhắc tên repo HW01-MLClass trong notebook nộp bài"

    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    assert not emoji_re.search(all_nb_source), "Phát hiện emoji trong notebook"
    assert not emoji_re.search(readme_text), "Phát hiện emoji trong README.md"

    for doc_name, doc_text in [("notebook", all_nb_source), ("README.md", readme_text)]:
        assert "2451062013" not in doc_text, f"Còn MSSV cũ trong {doc_name}"
        assert "Lê Nguyễn Đức Anh" in doc_text, f"Thiếu tên sinh viên trong {doc_name}"
        assert "2451060001" in doc_text, f"Thiếu MSSV 2451060001 trong {doc_name}"
