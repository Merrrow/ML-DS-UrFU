"""Запуск сравнения моделей и сохранение результатов лабораторной."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from ensemble_models import make_estimators, make_pipeline, run_ensemble_experiment
from grader_contracts.ensembles import EnsembleInput


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "german.csv"
TARGET_COLUMN = "Creditability"
RANDOM_SEED = 42
TEST_SIZE = 0.2


def calculate_metrics(y_true: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
    }


def main() -> None:
    data = pd.read_csv(DATA_PATH, sep=";")
    target = data.pop(TARGET_COLUMN).astype(int)
    features = data

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=target,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    estimators = make_estimators(RANDOM_SEED)
    experiment_rows = []

    for name, estimator in estimators.items():
        pipeline = make_pipeline(X_train, estimator)
        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,
        )

        # Test используется только для подсчёта итоговых метрик. Выбор модели
        # выполняется ниже по среднему ROC-AUC на train cross-validation.
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = pipeline.predict(X_test)
        test_metrics = calculate_metrics(y_test.to_numpy(), predictions, probabilities)

        experiment_rows.append(
            {
                "model_name": name,
                "cv_roc_auc_mean": float(cv_scores.mean()),
                "cv_roc_auc_std": float(cv_scores.std()),
                "test_metrics": test_metrics,
            }
        )
        print(
            f"{name}: CV ROC-AUC={cv_scores.mean():.4f} "
            f"(+/- {cv_scores.std():.4f}), test ROC-AUC={test_metrics['roc_auc']:.4f}"
        )

    selected_cv = max(experiment_rows, key=lambda row: row["cv_roc_auc_mean"])
    contract_result = run_ensemble_experiment(
        EnsembleInput(
            train_features=X_train,
            train_target=y_train,
            test_features=X_test,
            test_target=y_test,
            random_seed=RANDOM_SEED,
        )
    )

    selected_test_metrics = {
        "roc_auc": contract_result.roc_auc,
        "accuracy": contract_result.accuracy,
        "precision": contract_result.precision,
        "recall": contract_result.recall,
        "f1": contract_result.f1,
    }

    # Зафиксируем, что CV выбрала именно модель, реализованную в контракте.
    if selected_cv["model_name"] != contract_result.model_name:
        print(
            "Внимание: лучший результат CV у другой модели: "
            f"{selected_cv['model_name']}. Контрактная функция по заданию остаётся "
            f"зафиксирована на {contract_result.model_name}."
        )

    results = {
        "dataset": "German Credit",
        "target": TARGET_COLUMN,
        "target_positive_class": 1,
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_SEED,
            "stratified": True,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "cross_validation": {
            "method": "StratifiedKFold",
            "n_splits": 5,
            "shuffle": True,
            "random_state": RANDOM_SEED,
            "selection_metric": "mean ROC-AUC on training folds",
        },
        "selected_model_by_cv": selected_cv["model_name"],
        "contract_model": contract_result.model_name,
        "contract_model_metrics": selected_test_metrics,
        "experiments": experiment_rows,
    }

    (ROOT / "experiment_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # График отражает CV, по которой и выбиралась модель; тестовые данные
    # в выборе модели не участвуют.
    ordered = sorted(experiment_rows, key=lambda row: row["cv_roc_auc_mean"], reverse=True)
    names = [row["model_name"] for row in ordered]
    means = [row["cv_roc_auc_mean"] for row in ordered]
    errors = [row["cv_roc_auc_std"] for row in ordered]
    plt.figure(figsize=(10, 5))
    plt.barh(names[::-1], means[::-1], xerr=errors[::-1], capsize=4)
    plt.xlabel("Mean ROC-AUC (5-fold CV on training data)")
    plt.title("Сравнение моделей по кросс-валидации")
    plt.xlim(0.5, 1.0)
    plt.tight_layout()
    plt.savefig(ROOT / "cv_roc_auc.png", dpi=160)
    plt.close()

    print("\nВыбранная по CV модель:", selected_cv["model_name"])
    print("Контрактная модель:", contract_result.model_name)
    print("Итоговые метрики контрактной модели:", selected_test_metrics)
    print("Результаты записаны в experiment_results.json")


if __name__ == "__main__":
    main()
