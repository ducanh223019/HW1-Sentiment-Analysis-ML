"""Định nghĩa 9 thuật toán cốt lõi Lab03 + 5 thuật toán mở rộng + Dummy baseline.

Kiến trúc hai tầng kết hợp khung bài học Lab03 và các mô hình hiệu năng cao cho văn bản thưa:
- Lab03 Core (9): Naive Bayes, Logistic Regression, KNN, SVM, Decision Tree,
  Random Forest, Hard Voting, Bagging, AdaBoost.
- Mở rộng (5): Complement NB, RBF SVM (Platt calibration), Extra Trees,
  Soft Voting (5 họ đa dạng), Stacking (5-fold OOF).
- Baseline (1): Dummy (most_frequent).

Sinh viên thực hiện: Lê Nguyễn Đức Anh — MSSV: 2451060001.
"""

from __future__ import annotations

import json
from typing import Any

from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .data_prep import RANDOM_STATE

FEATURES: list[str] = ["BoW", "TF-IDF"]

MODEL_GROUPS: dict[str, str] = {
    "Naive Bayes": "Single ML",
    "Complement NB": "Single ML",
    "Logistic Regression": "Single ML",
    "KNN": "Single ML",
    "SVM": "Single ML",
    "RBF SVM": "Single ML",
    "Decision Tree": "Single ML",
    "Random Forest": "Ensemble Learning",
    "Extra Trees": "Ensemble Learning",
    "Hard Voting": "Ensemble Learning",
    "Bagging": "Ensemble Learning",
    "AdaBoost": "Ensemble Learning",
    "Soft Voting": "Ensemble Learning",
    "Stacking": "Ensemble Learning",
}

MODEL_SCOPES: dict[str, str] = {
    "Naive Bayes": "Lab03 Core",
    "Complement NB": "Mở rộng",
    "Logistic Regression": "Lab03 Core",
    "KNN": "Lab03 Core",
    "SVM": "Lab03 Core",
    "RBF SVM": "Mở rộng",
    "Decision Tree": "Lab03 Core",
    "Random Forest": "Lab03 Core",
    "Extra Trees": "Mở rộng",
    "Hard Voting": "Lab03 Core",
    "Bagging": "Lab03 Core",
    "AdaBoost": "Lab03 Core",
    "Soft Voting": "Mở rộng",
    "Stacking": "Mở rộng",
}

DUMMY_NAME = "Dummy"

# Lưới siêu tham số gọn, có chủ đích (71 candidates x 2 features = 142 lượt tuning).
# Giá trị đầu tiên (Candidate_ID=0) luôn khớp chính xác tham số mặc định của từng estimator.
PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "Naive Bayes": {"alpha": [1.0, 0.1, 0.5, 2.0]},
    "Complement NB": {"alpha": [1.0, 0.1, 0.5, 2.0]},
    "Logistic Regression": {"C": [1.0, 0.1, 0.5, 3.0, 5.0, 10.0]},
    "KNN": {"n_neighbors": [5, 3, 9, 15, 25], "weights": ["uniform", "distance"]},
    "SVM": {"C": [1.0, 0.1, 0.5, 2.0, 5.0]},
    "RBF SVM": {"estimator__C": [1.0, 0.5, 2.0, 5.0]},
    "Decision Tree": {"max_depth": [None, 5, 10, 20, 40]},
    "Random Forest": {"n_estimators": [50, 100, 200], "max_features": ["sqrt", "log2"]},
    "Extra Trees": {"n_estimators": [100, 200], "max_features": ["sqrt", "log2"]},
    "Hard Voting": {"lr__C": [1.0, 3.0], "svm__C": [1.0, 0.1, 0.5]},
    "Bagging": {"n_estimators": [30, 15, 50, 100]},
    "AdaBoost": {"n_estimators": [50, 200, 400], "learning_rate": [1.0, 0.5]},
    "Soft Voting": {
        "weights": [
            None,
            [2.5, 2.0, 2.0, 1.5, 1.0],
            [2.0, 1.5, 1.5, 1.5, 1.0],
            [3.0, 2.0, 2.0, 1.0, 1.0],
        ]
    },
    "Stacking": {"final_estimator__C": [1.0, 0.1, 0.5]},
}


def get_model_group(model_name: str) -> str:
    """Trả về nhóm mô hình (Single ML, Ensemble Learning hoặc Baseline)."""
    if model_name == DUMMY_NAME:
        return "Baseline"
    if model_name not in MODEL_GROUPS:
        raise ValueError(f"Thuật toán không nằm trong danh sách hỗ trợ: {model_name}")
    return MODEL_GROUPS[model_name]


def get_model_scope(model_name: str) -> str:
    """Trả về phạm vi thuật toán (Lab03 Core, Mở rộng hoặc Baseline)."""
    if model_name == DUMMY_NAME:
        return "Baseline"
    if model_name not in MODEL_SCOPES:
        raise ValueError(f"Thuật toán không nằm trong danh sách hỗ trợ: {model_name}")
    return MODEL_SCOPES[model_name]


def get_vectorizer(feature: str) -> CountVectorizer | TfidfVectorizer:
    """Khởi tạo vectorizer đồng nhất hoàn toàn để so sánh công bằng BoW vs TF-IDF."""
    common_params: dict[str, Any] = {
        "ngram_range": (1, 2),
        "min_df": 1,
        "token_pattern": r"(?u)\b\w+\b",
        "lowercase": True,
    }
    if feature == "BoW":
        return CountVectorizer(**common_params)
    if feature == "TF-IDF":
        return TfidfVectorizer(**common_params)
    raise ValueError(f"Phương pháp biểu diễn không hợp lệ: {feature}")


def get_single_models() -> dict[str, BaseEstimator]:
    """Khởi tạo 7 mô hình đơn lẻ (5 Lab03 Core + 2 Mở rộng)."""
    return {
        "Naive Bayes": MultinomialNB(alpha=1.0),
        "Complement NB": ComplementNB(alpha=1.0, norm=False),
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=1000, random_state=RANDOM_STATE
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5, metric="cosine", algorithm="brute", weights="uniform"
        ),
        "SVM": LinearSVC(C=1.0, max_iter=5000, random_state=RANDOM_STATE),
        "RBF SVM": CalibratedClassifierCV(
            SVC(C=1.0, kernel="rbf", gamma="scale", random_state=RANDOM_STATE),
            cv=3,
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    }


def get_ensemble_models() -> dict[str, BaseEstimator]:
    """Khởi tạo 7 mô hình tổ hợp (4 Lab03 Core + 3 Mở rộng)."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=50,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=100,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Hard Voting": VotingClassifier(
            estimators=[
                ("nb", MultinomialNB(alpha=1.0)),
                (
                    "lr",
                    LogisticRegression(
                        C=1.0, max_iter=1000, random_state=RANDOM_STATE
                    ),
                ),
                ("svm", LinearSVC(C=1.0, max_iter=5000, random_state=RANDOM_STATE)),
            ],
            voting="hard",
        ),
        "Bagging": BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
            n_estimators=30,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
            n_estimators=50,
            learning_rate=1.0,
            random_state=RANDOM_STATE,
        ),
        "Soft Voting": VotingClassifier(
            estimators=[
                ("cnb", ComplementNB(alpha=0.5, norm=False)),
                (
                    "lr",
                    LogisticRegression(
                        C=3.0, max_iter=1000, random_state=RANDOM_STATE
                    ),
                ),
                (
                    "svm",
                    CalibratedClassifierCV(
                        LinearSVC(C=0.5, max_iter=5000, random_state=RANDOM_STATE),
                        cv=3,
                    ),
                ),
                (
                    "rbf",
                    CalibratedClassifierCV(
                        SVC(
                            C=2.0,
                            kernel="rbf",
                            gamma="scale",
                            random_state=RANDOM_STATE,
                        ),
                        cv=3,
                    ),
                ),
                (
                    "et",
                    ExtraTreesClassifier(
                        n_estimators=100,
                        max_features="log2",
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ],
            voting="soft",
            weights=None,
        ),
        "Stacking": StackingClassifier(
            estimators=[
                ("cnb", ComplementNB(alpha=0.5, norm=False)),
                (
                    "lr",
                    LogisticRegression(
                        C=3.0, max_iter=1000, random_state=RANDOM_STATE
                    ),
                ),
                ("svm", LinearSVC(C=0.5, max_iter=5000, random_state=RANDOM_STATE)),
                (
                    "rbf",
                    SVC(
                        C=2.0,
                        kernel="rbf",
                        gamma="scale",
                        random_state=RANDOM_STATE,
                    ),
                ),
                # ExtraTrees dùng n_jobs=1 bên trong Stacking để tránh nested joblib trên Windows
                (
                    "et",
                    ExtraTreesClassifier(
                        n_estimators=100,
                        max_features="log2",
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                ),
            ],
            final_estimator=LogisticRegression(
                C=1.0, max_iter=1000, random_state=RANDOM_STATE
            ),
            stack_method="auto",
            cv=5,
            n_jobs=-1,
        ),
    }


def get_models() -> dict[str, BaseEstimator]:
    """Trả về đầy đủ 14 thuật toán (9 Lab03 Core + 5 Mở rộng) theo thứ tự chuẩn."""
    return {**get_single_models(), **get_ensemble_models()}


def get_dummy_model() -> DummyClassifier:
    """Khởi tạo mô hình cơ sở đoán lớp đa số (DummyClassifier)."""
    return DummyClassifier(strategy="most_frequent")


def get_candidates(model_name: str) -> list[dict[str, Any]]:
    """Sinh danh sách ứng viên siêu tham số; phần tử đầu tiên (ID=0) khớp giá trị mặc định."""
    if model_name not in PARAM_GRIDS:
        raise KeyError(f"Không có lưới siêu tham số cho thuật toán: {model_name}")
    grid = PARAM_GRIDS[model_name]
    candidates = list(ParameterGrid(grid))
    # Đảm bảo Candidate_ID=0 khớp chính xác giá trị đầu tiên của mọi tham số trong PARAM_GRIDS
    default_expected = {k: vals[0] for k, vals in grid.items()}
    if candidates[0] != default_expected:
        candidates = [default_expected] + [c for c in candidates if c != default_expected]
    return candidates


def format_params(params: dict[str, Any] | str) -> str:
    """Tuần tự hóa bộ siêu tham số thành JSON ổn định để lưu CSV và khôi phục kiểu chính xác."""
    if isinstance(params, str):
        parsed = json.loads(params)
        return json.dumps(parsed, sort_keys=True)
    return json.dumps(params, sort_keys=True)


def build_pipeline(
    feature: str,
    estimator: BaseEstimator,
    params: dict[str, Any] | str | None = None,
) -> Pipeline:
    """Đóng gói vectorizer và bản sao mô hình trong sklearn Pipeline; áp dụng classifier__<param>."""
    clf = clone(estimator)
    pipeline = Pipeline([
        ("vectorizer", get_vectorizer(feature)),
        ("classifier", clf),
    ])
    if params is not None:
        param_dict = json.loads(params) if isinstance(params, str) else dict(params)
        if param_dict:
            prefixed = {
                k if k.startswith("classifier__") else f"classifier__{k}": v
                for k, v in param_dict.items()
            }
            pipeline.set_params(**prefixed)
    return pipeline
