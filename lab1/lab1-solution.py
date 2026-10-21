from pyod.utils.data import generate_data
import matplotlib.pyplot as plt
import numpy as np

def plot_points(X_train, y_train):
    normal_points = X_train[y_train == 0]
    outlier_points = X_train[y_train == 1]

    plt.scatter(
        normal_points[:, 0],
        normal_points[:, 1],
        color="blue",
        label="Normal"
    )

    plt.scatter(
        outlier_points[:, 0],
        outlier_points[:, 1],
        color="red",
        label="Outlier"
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("Training samples - normal vs outliers")
    plt.legend()
    plt.show()

def solution_ex1(no_samples_train = 400, no_samples_test = 100, contamination_rate = 0.1):

    X_train, X_test, y_train, y_test = generate_data(
    n_train=no_samples_train,
    n_test=no_samples_test,
    n_features=2,
    contamination=contamination_rate,
    random_state=56
    )

    #plot_points(X_train, y_train)
    #plot_points(X_test, y_test)
    return X_train, X_test, y_train, y_test

from pyod.models.knn import KNN
from sklearn.metrics import confusion_matrix, roc_curve, auc

def plot_roc(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores)

    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random classifier")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True)
    plt.show()

def solution_ex2():
    X_train, X_test, y_train, y_test = solution_ex1()
    model = KNN(contamination=0.2)
    model.fit(X_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    tn_test, fp_test, fn_test, tp_test = confusion_matrix(y_test, y_test_pred).ravel()
    tpr_test = tp_test / (tp_test + fn_test)
    tnr_test = tn_test / (tn_test + fp_test)
    balanced_accuracy_test = (tpr_test + tnr_test) / 2

    tn_train, fp_train, fn_train, tp_train = confusion_matrix(y_train, y_train_pred).ravel()
    tpr_train = tp_train / (tp_train + fn_train)
    tnr_train = tn_train / (tn_train + fp_train)
    balanced_accuracy_train  = (tpr_train + tnr_train) / 2

    print(f'Balanced accuracy on test: {balanced_accuracy_test}')
    print(f'Balanced accuracy on train: {balanced_accuracy_train}')

    test_scores = model.decision_function(X_test)
    train_scores = model.decision_function(X_train)
    # plot_roc(test_scores, y_test)
    plot_roc(train_scores, y_train)

def solution_ex3(no_samples_train = 1000, contamination_rate = 0.1):
    X_train, y_train = generate_data(
        n_train=no_samples_train,
        n_test=0,
        n_features=1,
        contamination=contamination_rate,
        train_only=True,
        random_state=56
    )

    # compute mean, std, and z scores
    values = X_train[:, 0]
    mean = np.mean(values)
    std = np.std(values)
    z_scores = np.abs((values - mean) / std)

    # the largest contamination_rate scores are marked as anomalies
    threshold = np.quantile(z_scores, 1 - contamination_rate)
    y_train_pred = (z_scores > threshold).astype(int)

    tn_train, fp_train, fn_train, tp_train = confusion_matrix(y_train, y_train_pred).ravel()
    tpr_train = tp_train / (tp_train + fn_train)
    tnr_train = tn_train / (tn_train + fp_train)
    balanced_accuracy_train = (tpr_train + tnr_train) / 2

    print(f'Z-score threshold: {threshold}')
    print(f'Predicted outliers: {np.sum(y_train_pred)}')
    print(f'Balanced accuracy on train: {balanced_accuracy_train}')


def solution_ex4(no_samples_train = 1000, contamination_rate = 0.1):
    rng = np.random.default_rng(56)
    no_outliers = int(no_samples_train * contamination_rate)
    no_normal = no_samples_train - no_outliers

    mean_vector = np.array([2, 1])
    covariance_matrix = np.array([
        [3, 2],
        [2, 2]
    ])
    L = np.linalg.cholesky(covariance_matrix)

    normal_samples = rng.standard_normal((no_normal, 2))
    outlier_samples = rng.uniform(-5, 5, size=(no_outliers, 2))
    samples = np.vstack((normal_samples, outlier_samples))

    X_train = samples @ L.T + mean_vector
    y_train = np.concatenate((np.zeros(no_normal), np.ones(no_outliers))).astype(int)

    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    z_scores = np.abs((X_train - mean) / std)

    scores = np.max(z_scores, axis=1)
    threshold = np.quantile(scores, 1 - contamination_rate)
    y_train_pred = (scores > threshold).astype(int)

    tn_train, fp_train, fn_train, tp_train = confusion_matrix(y_train, y_train_pred).ravel()
    tpr_train = tp_train / (tp_train + fn_train)
    tnr_train = tn_train / (tn_train + fp_train)
    balanced_accuracy_train = (tpr_train + tnr_train) / 2

    print(f'Z-score threshold: {threshold}')
    print(f'Predicted outliers: {np.sum(y_train_pred)}')
    print(f'Balanced accuracy on train: {balanced_accuracy_train}')



# solution_ex1()
# solution_ex2()
# solution_ex3()
solution_ex4()

