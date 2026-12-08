import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pyod.models.deep_svdd import DeepSVDD
from pyod.models.ocsvm import OCSVM
from pyod.utils.data import generate_data
from pyod.utils.utility import standardizer
from scipy.io import loadmat
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


def plot_points(ax, X, y, title):
    for label, color, name in [(0, "tab:blue", "Inliers"), (1, "tab:red", "Outliers")]:
        points = X[y == label]
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=color, s=12, label=name)

    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel("x3")


def print_metrics(name, y_test, y_pred, test_scores):
    ba = balanced_accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, test_scores)
    print(f"{name} | Test BA={ba:.4f} | Test ROC AUC={auc:.4f}", flush=True)


def solution_ex1():
    contamination = 0.15
    X_train, X_test, y_train, y_test = generate_data(
        n_train=300,
        n_test=200,
        n_features=3,
        contamination=contamination,
        random_state=56,
    )

    models = [
        ("OCSVM (linear)", OCSVM(kernel="linear", nu=contamination, contamination=contamination)),
        ("OCSVM (RBF)", OCSVM(kernel="rbf", nu=contamination, contamination=contamination)),
        ("DeepSVDD", DeepSVDD(
            n_features=X_train.shape[1],
            hidden_neurons=[64, 32],
            contamination=contamination,
            random_state=56,
            verbose=0,
        )),
    ]

    for name, model in models:
        np.random.seed(56)
        model.fit(X_train)
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        print_metrics(name, y_test, y_test_pred, model.decision_function(X_test))

        fig, axes = plt.subplots(
            2, 2, figsize=(11, 9), subplot_kw={"projection": "3d"}, layout="constrained"
        )
        plot_points(axes[0, 0], X_train, y_train, "Train - ground truth")
        plot_points(axes[0, 1], X_train, y_train_pred, "Train - predicted")
        plot_points(axes[1, 0], X_test, y_test, "Test - ground truth")
        plot_points(axes[1, 1], X_test, y_test_pred, "Test - predicted")
        axes[0, 0].legend()
        fig.suptitle(name)


def solution_ex2():
    dataset_path = Path(__file__).resolve().parents[1] / "lab2" / "cardio.mat"
    data = loadmat(dataset_path)
    X = data["X"]
    y = data["y"].ravel().astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.4, random_state=56, stratify=y
    )

    contamination = float(y_train.mean())
    y_train = 1 - 2 * y_train
    y_test = 1 - 2 * y_test

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("ocsvm", OneClassSVM()),
    ])
    nu_values = [0.05, contamination, 0.15, 0.25]
    param_grid = [
        {"ocsvm__kernel": ["linear"], "ocsvm__nu": nu_values},
        {
            "ocsvm__kernel": ["rbf", "poly", "sigmoid"],
            "ocsvm__gamma": ["scale", 0.01, 0.1, 1.0],
            "ocsvm__nu": nu_values,
        },
    ]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=56)
    search = GridSearchCV(pipeline, param_grid, scoring="balanced_accuracy", cv=cv)
    search.fit(X_train, y_train)

    y_pred = search.predict(X_test)
    ba = balanced_accuracy_score(y_test, y_pred)
    print(f"Best parameters: {search.best_params_}")
    print(f"Mean CV BA={search.best_score_:.4f} | Test BA={ba:.4f}", flush=True)


def solution_ex3():
    dataset_path = Path(__file__).resolve().parents[1] / "lab3" / "shuttle.mat"
    data = loadmat(dataset_path)
    X = data["X"]
    y = data["y"].ravel().astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.5, random_state=56, stratify=y
    )
    X_train, X_test = standardizer(X_train, X_test)
    contamination = float(y_train.mean())

    model = OCSVM(kernel="rbf", nu=contamination, contamination=contamination)
    model.fit(X_train)
    print_metrics(
        "OCSVM (RBF)", y_test, model.predict(X_test), model.decision_function(X_test)
    )

    for hidden_neurons in [[32, 16], [64, 32], [64, 32, 16]]:
        np.random.seed(56)
        model = DeepSVDD(
            n_features=X_train.shape[1],
            hidden_neurons=hidden_neurons,
            preprocessing=False, 
            contamination=contamination,
            epochs=30,
            batch_size=512,
            random_state=56,
            verbose=0,
        )
        model.fit(X_train)
        print_metrics(
            f"DeepSVDD {hidden_neurons}",
            y_test,
            model.predict(X_test),
            model.decision_function(X_test),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exercise", nargs="?", choices=["1", "2", "3", "all"], default="all")
    exercise = parser.parse_args().exercise

    if exercise in ("1", "all"):
        print("\nExercise 1 - Synthetic data", flush=True)
        solution_ex1()
    if exercise in ("2", "all"):
        print("\nExercise 2 - Cardio", flush=True)
        solution_ex2()
    if exercise in ("3", "all"):
        print("\nExercise 3 - Shuttle", flush=True)
        solution_ex3()

    if exercise in ("1", "all"):
        plt.show()
