from pathlib import Path
import sys

from scipy.io import loadmat
from sklearn.datasets import make_blobs
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt
from pyod.models.iforest import IForest
from pyod.models.dif import DIF
from pyod.models.loda import LODA
from pyod.utils.utility import standardizer

def compute_score(point, directions, histograms):
    point_probabilities = []

    for direction, (probabilities, bin_edges) in zip(directions, histograms):
        projected_value = point @ direction

        if projected_value < bin_edges[0] or projected_value > bin_edges[-1]:
            probability = 0.0
        else:
            bin_index = np.searchsorted(bin_edges[1:-1], projected_value, side="right")
            probability = probabilities[bin_index]

        point_probabilities.append(probability)

    return np.mean(point_probabilities)

def solution_ex1():
    no_samples = 500

    X_train, _ = make_blobs(
        n_samples=no_samples,
        n_features=2,
        centers=[(0, 0)],
        cluster_std=1.0,
        random_state=56,
    )

    print(X_train.shape)  # (500, 2)
    rng = np.random.default_rng(56)
    no_projections = 5
    no_bins = 30

    directions = rng.multivariate_normal(
        mean=[0, 0],
        cov=np.eye(2),
        size=no_projections,
    )
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    histograms = []

    for direction in directions:
        projected_train = X_train @ direction

        lower_bound = projected_train.min() - 0.5
        upper_bound = projected_train.max() + 0.5

        counts, bin_edges = np.histogram(
            projected_train,
            bins=no_bins,
            range=(lower_bound, upper_bound),
        )

        probabilities = counts / len(projected_train)
        histograms.append((probabilities, bin_edges))

    X_test = rng.uniform(-3, 3, size=(500, 2))

    test_scores = [
        compute_score(point, directions, histograms)
        for point in X_test
    ]

    plt.figure(figsize=(7, 6))
    scatter = plt.scatter(
        X_test[:, 0],
        X_test[:, 1],
        c=test_scores,
        cmap="viridis",
        s=25,
    )
    plt.colorbar(scatter, label="Mean bin probability")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("LODA scores on test points")
    plt.gca().set_aspect("equal")
    plt.tight_layout()


def solution_ex2():
    X_train, _ = make_blobs(
        n_samples=[500, 500],
        centers=[(10, 0), (0, 10)],
        cluster_std=1.0,
        random_state=56,
    )

    # print(X_train.shape)  # (1000, 2)

    rng = np.random.default_rng(56)
    X_test = rng.uniform(-10, 20, size=(1000, 2))

    models = [
        ("Isolation Forest", IForest(contamination=0.02, random_state=56)),
        ("Deep Isolation Forest", DIF(contamination=0.02, random_state=56, hidden_neurons=[32, 64, 128])),
        ("LODA", LODA(contamination=0.02, n_bins=20)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)

    for ax, (name, model) in zip(axes, models):
        model.fit(X_train)
        test_scores = model.decision_function(X_test)

        scatter = ax.scatter(
            X_test[:, 0],
            X_test[:, 1],
            c=test_scores,
            cmap="viridis",
            s=15,
        )
        ax.set_title(name)
        ax.set_xlabel("x1")
        ax.set_aspect("equal")
        fig.colorbar(scatter, ax=ax, label="Anomaly score", shrink=0.75)

    axes[0].set_ylabel("x2")
    fig.tight_layout()

def solution_ex2_3d():
    X_train, _ = make_blobs(
        n_samples=[500, 500],
        centers=[(0, 10, 0), (10, 0, 10)],
        cluster_std=1.0,
        random_state=56,
    )

    rng = np.random.default_rng(56)
    X_test = rng.uniform(-10, 20, size=(1000, 3))

    models = [
        ("Isolation Forest", IForest(contamination=0.02, random_state=56)),
        ("Deep Isolation Forest", DIF(
            contamination=0.02,
            random_state=56,
            hidden_neurons=[32, 64, 128],
        )),
        ("LODA", LODA(contamination=0.02, n_bins=20)),
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 6),
        subplot_kw={"projection": "3d"},
        constrained_layout=True,
    )

    for ax, (name, model) in zip(axes, models):
        model.fit(X_train)
        test_scores = model.decision_function(X_test)

        scatter = ax.scatter(
            X_test[:, 0],
            X_test[:, 1],
            X_test[:, 2],
            c=test_scores,
            cmap="viridis",
            s=12,
            depthshade=False,
        )

        ax.set_title(name)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_zlabel("x3")
        ax.set_xlim(-10, 20)
        ax.set_ylim(-10, 20)
        ax.set_zlim(-10, 20)
        ax.set_box_aspect((1, 1, 1))

        fig.colorbar(scatter, ax=ax, label="Anomaly score", shrink=0.65)

def solution_ex3():
    dataset_path = Path(__file__).with_name("shuttle.mat")
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Place the ODDS Shuttle dataset at {dataset_path}")

    data = loadmat(dataset_path)
    X = data["X"]
    y = data["y"].ravel().astype(int)
    no_splits = 10
    results = {"IForest": [], "LODA": [], "DIF": []}

    for split_index in range(no_splits):
        seed = 56 + split_index
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.4, random_state=seed, stratify=y
        )
        X_train, X_test = standardizer(X_train, X_test)
        contamination = float(y_train.mean())

        models = {
            "IForest": IForest(contamination=contamination, random_state=seed),
            "LODA": LODA(contamination=contamination),
            "DIF": DIF(
                contamination=contamination,
                random_state=seed,
                hidden_neurons=[32, 64, 128],
                n_ensemble=10,
            ),
        }

        for name, model in models.items():
            np.random.seed(seed) 
            model.fit(X_train)
            test_scores = model.decision_function(X_test)
            y_pred = (test_scores > model.threshold_).astype(int)
            ba = balanced_accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, test_scores)
            results[name].append((ba, auc))
            print(f"Split {split_index + 1:2}/{no_splits} | {name:7} | BA={ba:.4f} | ROC AUC={auc:.4f}", flush=True)

    print(f"\nMean test metrics over {no_splits} splits")
    for name, scores in results.items():
        mean_ba, mean_auc = np.mean(scores, axis=0)
        print(f"{name:7} | BA={mean_ba:.4f} | ROC AUC={mean_auc:.4f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["3"]:
        solution_ex3()
    else:
        # solution_ex1()
        solution_ex2_3d()
        plt.show()
