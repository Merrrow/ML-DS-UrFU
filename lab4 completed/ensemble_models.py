"""Эксперимент с ансамблем моделей для классификации кредитоспособности."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from grader_contracts.ensembles import EnsembleInput, EnsembleResult


# В German Credit непрерывными являются эти три признака.
_CONTINUOUS_COLUMNS = {
    "Duration_of_Credit_monthly",
    "Credit_Amount",
    "Age_years",
}
# Те же признаки по позициям, если на входе передан numpy-массив.
_CONTINUOUS_INDICES = [1, 4, 12]


def make_preprocessor(features: Any) -> ColumnTransformer:
    """Собирает предобработку для DataFrame или обычного массива."""
    if isinstance(features, pd.DataFrame):
        continuous = [name for name in features.columns if name in _CONTINUOUS_COLUMNS]
        categorical = [name for name in features.columns if name not in continuous]
    else:
        array = np.asarray(features)
        if array.ndim != 2:
            raise ValueError("Признаки должны быть двумерной таблицей.")
        continuous = [i for i in _CONTINUOUS_INDICES if i < array.shape[1]]
        categorical = [i for i in range(array.shape[1]) if i not in continuous]

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, categorical),
            ("numeric", numeric_pipeline, continuous),
        ],
        remainder="drop",
        # После OneHotEncoder результат будет небольшим, поэтому dense-матрица
        # подходит и для GradientBoostingClassifier, и для остальных моделей.
        sparse_threshold=0.0,
    )


def make_estimators(random_seed: int = 42) -> dict[str, Any]:
    """Возвращает модели для экспериментов и итоговый soft-voting ансамбль."""
    random_forest = RandomForestClassifier(
        n_estimators=400,
        max_features="sqrt",
        min_samples_leaf=3,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_seed,
    )
    gradient_boosting = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.02,
        max_depth=2,
        min_samples_leaf=5,
        subsample=0.8,
        random_state=random_seed,
    )
    logistic_regression = LogisticRegression(
        C=0.3,
        max_iter=2000,
        class_weight="balanced",
        random_state=random_seed,
    )

    voting = VotingClassifier(
        estimators=[
            ("random_forest", random_forest),
            ("gradient_boosting", gradient_boosting),
            ("logistic_regression", logistic_regression),
        ],
        voting="soft",
        weights=[2, 2, 1],
        n_jobs=1,
    )

    return {
        "Logistic Regression": logistic_regression,
        "Random Forest": random_forest,
        "Gradient Boosting": gradient_boosting,
        "VotingClassifier (RF + GB + Logistic Regression)": voting,
    }


def make_pipeline(features: Any, estimator: Any) -> Pipeline:
    """Создаёт полный pipeline: предобработка + классификатор."""
    return Pipeline(
        steps=[
            ("preprocessing", make_preprocessor(features)),
            ("classifier", estimator),
        ]
    )


def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    """Обучает soft-voting ансамбль только на train и оценивает на test."""
    train_target = np.asarray(data.train_target).ravel()
    test_target = np.asarray(data.test_target).ravel()

    model_name = "VotingClassifier (RF + GB + Logistic Regression)"
    estimator = make_estimators(data.random_seed)[model_name]
    model = make_pipeline(data.train_features, estimator)
    model.fit(data.train_features, train_target)

    classes = np.asarray(model.named_steps["classifier"].classes_)
    positive_class = 1 if 1 in classes else classes[-1]
    positive_index = int(np.flatnonzero(classes == positive_class)[0])
    probabilities = model.predict_proba(data.test_features)[:, positive_index]
    predictions = model.predict(data.test_features)

    if np.unique(test_target).size > 1:
        roc_auc = float(roc_auc_score(test_target, probabilities))
    else:
        roc_auc = float("nan")

    return EnsembleResult(
        model_name=model_name,
        probabilities=probabilities,
        predictions=predictions,
        roc_auc=roc_auc,
        accuracy=float(accuracy_score(test_target, predictions)),
        precision=float(
            precision_score(test_target, predictions, pos_label=positive_class, zero_division=0)
        ),
        recall=float(
            recall_score(test_target, predictions, pos_label=positive_class, zero_division=0)
        ),
        f1=float(f1_score(test_target, predictions, pos_label=positive_class, zero_division=0)),
    )
