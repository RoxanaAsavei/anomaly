import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.io import loadmat
from pyod.utils.utility import standardizer
from pyod.models.combination import average, maximization
from sklearn.model_selection import train_test_split
from pyod.utils.data import generate_data_clusters
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from sklearn.datasets import make_blobs
from sklearn.metrics import confusion_matrix


def solution_ex1():
    a = 2
    b = 1
    no_samples = 100
    no_special = 10
    noise_means = [0, 3]
    noise_variances = [0.25, 4, 16]

    plt.figure(figsize=(16, 9))
    plot_no = 1

    for noise_mean in noise_means:
        for noise_variance in noise_variances:
            rng = np.random.default_rng(56)
            x = rng.uniform(-5, 5, size=no_samples)
            x_high_x = rng.choice([-1, 1], size=no_special) * rng.uniform(8, 12, size=no_special)
            x_high_y = rng.uniform(-5, 5, size=no_special)
            x_high_xy = rng.choice([-1, 1], size=no_special) * rng.uniform(8, 12, size=no_special)

            noise = rng.normal(noise_mean, np.sqrt(noise_variance), size=no_samples)
            y = a * x + b + noise
            y_high_x = a * x_high_x + b + rng.normal(
                noise_mean, np.sqrt(noise_variance), size=no_special
            )
            y_high_y = a * x_high_y + b + rng.normal(
                noise_mean, np.sqrt(noise_variance + 100), size=no_special
            )
            y_high_xy = a * x_high_xy + b + rng.normal(
                noise_mean, np.sqrt(noise_variance + 100), size=no_special
            )

            x_all = np.concatenate((x, x_high_x, x_high_y, x_high_xy))
            y_all = np.concatenate((y, y_high_x, y_high_y, y_high_xy))

            X = np.column_stack((np.ones(len(x_all)), x_all))
            H = X @ np.linalg.inv(X.T @ X) @ X.T
            scores = np.diag(H)
            highest = np.argsort(scores)[-10:]

            plt.subplot(2, 3, plot_no)
            plt.scatter(x, y, color="blue", label="Regular points")
            plt.scatter(x_high_x, y_high_x, color="orange", label="High variance on x")
            plt.scatter(x_high_y, y_high_y, color="green", label="High variance on y")
            plt.scatter(x_high_xy, y_high_xy, color="red", label="High variance on x and y")
            plt.scatter(
                x_all[highest], y_all[highest], s=100,
                facecolors="none", edgecolors="black", label="Highest leverage"
            )

            line_x = np.array([-12, 12])
            plt.plot(line_x, a * line_x + b, color="black", label="y = 2x + 1")
            plt.xlabel("x1")
            plt.ylabel("y")
            plt.title(f"Mean = {noise_mean}, variance = {noise_variance}")
            if plot_no == 1:
                plt.legend(fontsize=7)
            plot_no += 1

    plt.suptitle("leverage scores, one input variable")
    plt.tight_layout()


def solution_ex1_2d():
    a = 2
    b = -1
    c = 1
    no_samples = 100
    no_special = 10
    noise_means = [0, 3]
    noise_variances = [0.25, 4, 16]

    fig = plt.figure(figsize=(16, 9))
    plot_no = 1

    for noise_mean in noise_means:
        for noise_variance in noise_variances:
            rng = np.random.default_rng(56)
            x = rng.uniform(-5, 5, size=(no_samples, 2))
            x_high_x = rng.choice([-1, 1], size=(no_special, 2)) * rng.uniform(
                8, 12, size=(no_special, 2)
            )
            x_high_y = rng.uniform(-5, 5, size=(no_special, 2))
            x_high_xy = rng.choice([-1, 1], size=(no_special, 2)) * rng.uniform(
                8, 12, size=(no_special, 2)
            )

            noise = rng.normal(noise_mean, np.sqrt(noise_variance), size=no_samples)
            y = a * x[:, 0] + b * x[:, 1] + c + noise
            y_high_x = a * x_high_x[:, 0] + b * x_high_x[:, 1] + c + rng.normal(
                noise_mean, np.sqrt(noise_variance), size=no_special
            )
            y_high_y = a * x_high_y[:, 0] + b * x_high_y[:, 1] + c + rng.normal(
                noise_mean, np.sqrt(noise_variance + 100), size=no_special
            )
            y_high_xy = a * x_high_xy[:, 0] + b * x_high_xy[:, 1] + c + rng.normal(
                noise_mean, np.sqrt(noise_variance + 100), size=no_special
            )

            x_all = np.vstack((x, x_high_x, x_high_y, x_high_xy))
            y_all = np.concatenate((y, y_high_x, y_high_y, y_high_xy))

            X = np.column_stack((np.ones(len(x_all)), x_all))
            H = X @ np.linalg.inv(X.T @ X) @ X.T
            scores = np.diag(H)
            highest = np.argsort(scores)[-10:]

            ax = fig.add_subplot(2, 3, plot_no, projection="3d")
            ax.scatter(x[:, 0], x[:, 1], y, color="blue", label="Regular points")
            ax.scatter(
                x_high_x[:, 0], x_high_x[:, 1], y_high_x,
                color="orange", label="High variance on x"
            )
            ax.scatter(
                x_high_y[:, 0], x_high_y[:, 1], y_high_y,
                color="green", label="High variance on y"
            )
            ax.scatter(
                x_high_xy[:, 0], x_high_xy[:, 1], y_high_xy,
                color="red", label="High variance on x and y"
            )
            ax.scatter(
                x_all[highest, 0], x_all[highest, 1], y_all[highest], s=100,
                facecolors="none", edgecolors="black", label="Highest leverage"
            )

            x1, x2 = np.meshgrid(np.linspace(-12, 12, 10), np.linspace(-12, 12, 10))
            ax.plot_surface(x1, x2, a * x1 + b * x2 + c, color="gray", alpha=0.15)
            ax.set_xlabel("x1")
            ax.set_ylabel("x2")
            ax.set_zlabel("y")
            ax.set_title(f"Mean = {noise_mean}, variance = {noise_variance}")
            if plot_no == 1:
                ax.legend(fontsize=7)
            plot_no += 1

    plt.suptitle("Leverage scores, two input variables")
    plt.tight_layout()


def plot_points(X, y, title):
    normal_points = X[y == 0]
    outlier_points = X[y == 1]

    plt.scatter(normal_points[:, 0], normal_points[:, 1], color="blue", label="Normal")
    plt.scatter(outlier_points[:, 0], outlier_points[:, 1], color="red", label="Outlier")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(title)
    plt.legend()


def solution_ex2():
    contamination_rate = 0.1
    neighbors = [5, 10, 20, 40]

    X_train, X_test, y_train, y_test = generate_data_clusters(
        n_train=400,
        n_test=200,
        n_clusters=2,
        n_features=2,
        contamination=contamination_rate,
        random_state=56
    )

    for n_neighbors in neighbors:
        model = KNN(contamination=contamination_rate, n_neighbors=n_neighbors)
        model.fit(X_train)

        y_train_pred = model.labels_
        y_test_pred = model.predict(X_test)

        tn_train, fp_train, fn_train, tp_train = confusion_matrix(y_train, y_train_pred).ravel()
        tpr_train = tp_train / (tp_train + fn_train)
        tnr_train = tn_train / (tn_train + fp_train)
        balanced_accuracy_train = (tpr_train + tnr_train) / 2

        tn_test, fp_test, fn_test, tp_test = confusion_matrix(y_test, y_test_pred).ravel()
        tpr_test = tp_test / (tp_test + fn_test)
        tnr_test = tn_test / (tn_test + fp_test)
        balanced_accuracy_test = (tpr_test + tnr_test) / 2

        print(f'n_neighbors = {n_neighbors}')
        print(f'Balanced accuracy on train: {balanced_accuracy_train:.4f}')
        print(f'Balanced accuracy on test: {balanced_accuracy_test:.4f}')
        print()

        plt.figure(figsize=(12, 9))
        plt.subplot(2, 2, 1)
        plot_points(X_train, y_train, "Train - ground truth")
        plt.subplot(2, 2, 2)
        plot_points(X_train, y_train_pred, f"Train - predicted (BA = {balanced_accuracy_train:.3f})")
        plt.subplot(2, 2, 3)
        plot_points(X_test, y_test, "Test - ground truth")
        plt.subplot(2, 2, 4)
        plot_points(X_test, y_test_pred, f"Test - predicted (BA = {balanced_accuracy_test:.3f})")
        plt.suptitle(f"KNN, n_neighbors = {n_neighbors}")
        plt.tight_layout()


def solution_ex3():
    contamination_rate = 0.07
    neighbors = [5, 10, 20, 40]

    X, clusters = make_blobs(
        n_samples=[200, 100],
        n_features=2,
        centers=[(-10, -10), (10, 10)],
        cluster_std=[2, 6],
        random_state=56
    )

    for n_neighbors in neighbors:
        knn = KNN(contamination=contamination_rate, n_neighbors=n_neighbors)
        lof = LOF(contamination=contamination_rate, n_neighbors=n_neighbors)
        knn.fit(X)
        lof.fit(X)

        y_knn = knn.labels_
        y_lof = lof.labels_

        print(f'n_neighbors = {n_neighbors}')
        print(f'KNN outliers in dense cluster: {np.sum(y_knn[clusters == 0] == 1)} / 200')
        print(f'KNN outliers in sparse cluster: {np.sum(y_knn[clusters == 1] == 1)} / 100')
        print(f'LOF outliers in dense cluster: {np.sum(y_lof[clusters == 0] == 1)} / 200')
        print(f'LOF outliers in sparse cluster: {np.sum(y_lof[clusters == 1] == 1)} / 100')
        print()

        plt.figure(figsize=(12, 5))
        ax = plt.subplot(1, 2, 1)
        plot_points(X, y_knn, "KNN")
        plt.subplot(1, 2, 2, sharex=ax, sharey=ax)
        plot_points(X, y_lof, "LOF")
        plt.suptitle(f"Different cluster densities, n_neighbors = {n_neighbors}")
        plt.tight_layout()


def solution_ex4():
    data = loadmat(Path(__file__).with_name("cardio.mat"))
    X = data["X"]
    y = data["y"].ravel().astype(int)
    contamination_rate = np.mean(y)
    neighbors = range(30, 121, 10)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=56, stratify=y
    )
    X_train, X_test = standardizer(X_train, X_test)

    train_scores = np.zeros((len(X_train), len(neighbors)))
    test_scores = np.zeros((len(X_test), len(neighbors)))

    for i, n_neighbors in enumerate(neighbors):
        model = KNN(contamination=contamination_rate, n_neighbors=n_neighbors)
        model.fit(X_train)

        y_train_pred = model.labels_
        y_test_pred = model.predict(X_test)
        train_scores[:, i] = model.decision_scores_
        test_scores[:, i] = model.decision_function(X_test)

        tn_train, fp_train, fn_train, tp_train = confusion_matrix(y_train, y_train_pred).ravel()
        tpr_train = tp_train / (tp_train + fn_train)
        tnr_train = tn_train / (tn_train + fp_train)
        balanced_accuracy_train = (tpr_train + tnr_train) / 2

        tn_test, fp_test, fn_test, tp_test = confusion_matrix(y_test, y_test_pred).ravel()
        tpr_test = tp_test / (tp_test + fn_test)
        tnr_test = tn_test / (tn_test + fp_test)
        balanced_accuracy_test = (tpr_test + tnr_test) / 2

        print(f'n_neighbors = {n_neighbors}')
        print(f'Balanced accuracy on train: {balanced_accuracy_train:.4f}')
        print(f'Balanced accuracy on test: {balanced_accuracy_test:.4f}')
        print()

    train_scores, test_scores = standardizer(train_scores, test_scores)

    for name, combination in [("Average", average), ("Maximization", maximization)]:
        final_train_scores = combination(train_scores)
        final_test_scores = combination(test_scores)
        threshold = np.quantile(final_train_scores, 1 - contamination_rate)

        y_train_pred = (final_train_scores > threshold).astype(int)
        y_test_pred = (final_test_scores > threshold).astype(int)

        tn_train, fp_train, fn_train, tp_train = confusion_matrix(y_train, y_train_pred).ravel()
        tpr_train = tp_train / (tp_train + fn_train)
        tnr_train = tn_train / (tn_train + fp_train)
        balanced_accuracy_train = (tpr_train + tnr_train) / 2

        tn_test, fp_test, fn_test, tp_test = confusion_matrix(y_test, y_test_pred).ravel()
        tpr_test = tp_test / (tp_test + fn_test)
        tnr_test = tn_test / (tn_test + fp_test)
        balanced_accuracy_test = (tpr_test + tnr_test) / 2

        print(name)
        print(f'Threshold: {threshold:.4f}')
        print(f'Balanced accuracy on train: {balanced_accuracy_train:.4f}')
        print(f'Balanced accuracy on test: {balanced_accuracy_test:.4f}')
        print()


if __name__ == "__main__":
    # solution_ex1()
    # solution_ex1_2d()
    # solution_ex2()
    solution_ex4()
    plt.show()
