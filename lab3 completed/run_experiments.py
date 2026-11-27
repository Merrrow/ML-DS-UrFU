"""Запуск экспериментов для лабораторной №3."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from grader_contracts.linear_models import ClassificationInput, RegressionInput
from linear_models import (
    compare_classical_models,
    train_linear_regression,
    train_logistic_classifier,
)


BASE_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42


def classification_metrics(y_true, probabilities, predictions):
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
    }


def main():
    # 1. Линейная регрессия: прогноз Performance Index.
    students = pd.read_csv(BASE_DIR / "Student_Performance.csv")
    students["Extracurricular Activities"] = (
        students["Extracurricular Activities"].map({"No": 0, "Yes": 1})
    )

    x_reg = students.drop(columns=["Performance Index"]).to_numpy(dtype=float)
    y_reg = students["Performance Index"].to_numpy(dtype=float)

    x_reg_train, x_reg_test, y_reg_train, y_reg_test = train_test_split(
        x_reg, y_reg, test_size=0.2, random_state=RANDOM_STATE
    )

    reg_scaler = StandardScaler()
    x_reg_train = reg_scaler.fit_transform(x_reg_train)
    x_reg_test = reg_scaler.transform(x_reg_test)

    reg_input = RegressionInput(
        train_features=x_reg_train,
        train_target=y_reg_train,
        test_features=x_reg_test,
        test_target=y_reg_test,
        learning_rate=0.05,
        epochs=800,
    )
    reg_result = train_linear_regression(reg_input)
    reg_test_mse = mean_squared_error(y_reg_test, reg_result.predictions)

    # 2. Логистическая регрессия: Creditability (0/1).
    german = pd.read_csv(BASE_DIR / "german.csv", sep=";")
    x_cls = german.drop(columns=["Creditability"]).to_numpy(dtype=float)
    y_cls = german["Creditability"].to_numpy(dtype=int)

    x_cls_train, x_cls_test, y_cls_train, y_cls_test = train_test_split(
        x_cls,
        y_cls,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_cls,
    )

    cls_scaler = StandardScaler()
    x_cls_train = cls_scaler.fit_transform(x_cls_train)
    x_cls_test = cls_scaler.transform(x_cls_test)

    cls_input = ClassificationInput(
        train_features=x_cls_train,
        train_target=y_cls_train,
        test_features=x_cls_test,
        test_target=y_cls_test,
        learning_rate=0.1,
        epochs=1000,
    )
    own_result = train_logistic_classifier(cls_input)
    own_metrics = classification_metrics(
        y_cls_test, own_result.probabilities, own_result.predictions
    )

    # 3. Сравнение с готовыми моделями на том же train/test split.
    baseline_result = compare_classical_models(cls_input)

    def metrics_to_dict(metrics):
        return {
            "roc_auc": metrics.roc_auc,
            "accuracy": metrics.accuracy,
            "precision": metrics.precision,
            "recall": metrics.recall,
            "f1": metrics.f1,
        }

    results = {
        "linear_regression": {"test_mse": float(reg_test_mse)},
        "classification": {
            "own_logistic": own_metrics,
            "logistic_regression": metrics_to_dict(baseline_result.logistic_regression),
            "decision_tree": metrics_to_dict(baseline_result.decision_tree),
            "knn": metrics_to_dict(baseline_result.knn),
        },
    }

    with (BASE_DIR / "experiment_results.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    # Графики нужны, чтобы было видно, как менялась ошибка во время обучения.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(reg_result.loss_history)
    axes[0].set_title("Линейная регрессия")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("MSE")
    axes[0].grid(alpha=0.3)

    axes[1].plot(own_result.loss_history)
    axes[1].set_title("Логистическая регрессия")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Binary cross-entropy")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(BASE_DIR / "loss_curves.png", dpi=150)
    plt.close(fig)

    print("Результаты экспериментов:")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("\nПервые и последние значения функции потерь:")
    print(f"Regression: {reg_result.loss_history[0]:.4f} -> {reg_result.loss_history[-1]:.4f}")
    print(f"Classification: {own_result.loss_history[0]:.4f} -> {own_result.loss_history[-1]:.4f}")
    print("\nФайлы experiment_results.json и loss_curves.png сохранены.")


if __name__ == "__main__":
    main()
