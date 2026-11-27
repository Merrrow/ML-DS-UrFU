import numpy as np

from grader_contracts.linear_models import (
    BaselineComparisonResult,
    ClassificationInput,
    ClassificationMetrics,
    ClassificationResult,
    RegressionInput,
    RegressionResult,
)


def _prepare_features(features):
    """Приводит признаки к двумерному массиву NumPy."""
    x = np.asarray(features, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if x.ndim != 2:
        raise ValueError("Признаки должны быть двумерным массивом")
    if not np.isfinite(x).all():
        raise ValueError("В признаках есть NaN или бесконечные значения")
    return x


def _prepare_target(target, expected_size):
    y = np.asarray(target, dtype=float).reshape(-1)
    if y.shape[0] != expected_size:
        raise ValueError("Количество объектов и целевых значений не совпадает")
    if not np.isfinite(y).all():
        raise ValueError("В целевой переменной есть NaN или бесконечные значения")
    return y


def _sigmoid(z):
    # Ограничение нужно, чтобы exp не переполнялся на больших значениях.
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def train_linear_regression(data: RegressionInput) -> RegressionResult:
    """Обучает линейную регрессию пакетным градиентным спуском."""
    x_train = _prepare_features(data.train_features)
    x_test = _prepare_features(data.test_features)
    y_train = _prepare_target(data.train_target, x_train.shape[0])

    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("В train и test должно быть одинаковое число признаков")
    if data.epochs <= 0 or data.learning_rate <= 0:
        raise ValueError("Число эпох и learning_rate должны быть положительными")

    weights = np.zeros(x_train.shape[1], dtype=float)
    bias = 0.0
    loss_history = []
    n = x_train.shape[0]

    for _ in range(data.epochs):
        predictions = x_train @ weights + bias
        errors = predictions - y_train

        # Производные MSE по весам и смещению.
        grad_w = (2.0 / n) * (x_train.T @ errors)
        grad_b = 2.0 * np.mean(errors)

        weights -= data.learning_rate * grad_w
        bias -= data.learning_rate * grad_b

        # Записываем ошибку уже после обновления параметров.
        updated_predictions = x_train @ weights + bias
        loss_history.append(float(np.mean((updated_predictions - y_train) ** 2)))

    test_predictions = x_test @ weights + bias
    return RegressionResult(
        weights=weights,
        bias=float(bias),
        loss_history=loss_history,
        predictions=test_predictions,
    )


def train_logistic_classifier(data: ClassificationInput) -> ClassificationResult:
    """Обучает бинарную логистическую регрессию пакетным градиентным спуском."""
    x_train = _prepare_features(data.train_features)
    x_test = _prepare_features(data.test_features)
    y_train = _prepare_target(data.train_target, x_train.shape[0])

    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("В train и test должно быть одинаковое число признаков")
    if data.epochs <= 0 or data.learning_rate <= 0:
        raise ValueError("Число эпох и learning_rate должны быть положительными")
    if not np.isin(y_train, [0.0, 1.0]).all():
        raise ValueError("Для бинарной классификации метки должны быть 0 или 1")

    weights = np.zeros(x_train.shape[1], dtype=float)
    bias = 0.0
    loss_history = []
    n = x_train.shape[0]
    eps = 1e-12

    for _ in range(data.epochs):
        probabilities = _sigmoid(x_train @ weights + bias)

        # Градиент бинарной кросс-энтропии.
        grad_w = (x_train.T @ (probabilities - y_train)) / n
        grad_b = float(np.mean(probabilities - y_train))

        weights -= data.learning_rate * grad_w
        bias -= data.learning_rate * grad_b

        updated_probabilities = np.clip(
            _sigmoid(x_train @ weights + bias), eps, 1.0 - eps
        )
        loss = -np.mean(
            y_train * np.log(updated_probabilities)
            + (1.0 - y_train) * np.log(1.0 - updated_probabilities)
        )
        loss_history.append(float(loss))

    test_probabilities = _sigmoid(x_test @ weights + bias)
    test_predictions = (test_probabilities >= 0.5).astype(int)

    return ClassificationResult(
        weights=weights,
        bias=float(bias),
        loss_history=loss_history,
        probabilities=test_probabilities,
        predictions=test_predictions,
    )


def compare_classical_models(data: ClassificationInput) -> BaselineComparisonResult:
    """Сравнивает sklearn LogisticRegression, DecisionTree и KNN на одном split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier

    x_train = _prepare_features(data.train_features)
    x_test = _prepare_features(data.test_features)
    y_train = _prepare_target(data.train_target, x_train.shape[0]).astype(int)
    y_test = _prepare_target(data.test_target, x_test.shape[0]).astype(int)

    def get_metrics(model):
        probabilities = model.predict_proba(x_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        return ClassificationMetrics(
            roc_auc=float(roc_auc_score(y_test, probabilities)),
            accuracy=float(accuracy_score(y_test, predictions)),
            precision=float(precision_score(y_test, predictions, zero_division=0)),
            recall=float(recall_score(y_test, predictions, zero_division=0)),
            f1=float(f1_score(y_test, predictions, zero_division=0)),
        )

    logistic = LogisticRegression(max_iter=2000, random_state=42)
    tree = DecisionTreeClassifier(random_state=42)
    knn = KNeighborsClassifier(n_neighbors=5)

    logistic.fit(x_train, y_train)
    tree.fit(x_train, y_train)
    knn.fit(x_train, y_train)

    return BaselineComparisonResult(
        logistic_regression=get_metrics(logistic),
        decision_tree=get_metrics(tree),
        knn=get_metrics(knn),
    )
