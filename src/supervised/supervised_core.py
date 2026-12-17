
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from itertools import combinations

from sklearn.metrics import classification_report, roc_curve, auc
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.supervised.stubs import (
    stub_get_metrics_df,
    stub_generate_predictions,
    stub_compute_roc_data,
    stub_perform_split,
    stub_get_classifier,
    stub_train_model,
    stub_prepare_features,
    stub_encode_labels,
)
from src.utils import fallback_to


MODELS = {
    "lda": LinearDiscriminantAnalysis(priors=[0.5, 0.5]),
    "qda": QuadraticDiscriminantAnalysis(priors=[0.5, 0.5]),
    "logistic": LogisticRegression(max_iter=1000, random_state=42),
    "tree": DecisionTreeClassifier(max_depth=5, random_state=42),
}


@fallback_to(stub_prepare_features)
def prepare_features(df, target_var):
    y = df[target_var]
    X_PRE = df.drop(columns=[target_var])
    X = pd.get_dummies(X_PRE)
    return X, y


@fallback_to(stub_perform_split)
def perform_split(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=1999,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


@fallback_to(stub_get_classifier)
def get_classifier(model_type):
    if model_type not in MODELS:
        raise ValueError(f"Unknown model_type: {model_type}")
    return MODELS[model_type]


@fallback_to(stub_train_model)
def train_model(X, y, model_obj):
    model_obj.fit(X, y)
    return model_obj


@fallback_to(stub_generate_predictions)
def generate_predictions(X, model):
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)
    return y_pred, y_prob


@fallback_to(stub_get_metrics_df)
def get_metrics_df(y_test, y_pred):
    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0,
    )
    return pd.DataFrame(report).T.round(2)


@fallback_to(stub_encode_labels)
def encode_labels(y):
    encoder = LabelEncoder()
    return encoder.fit_transform(y)


@fallback_to(stub_compute_roc_data)
def compute_roc_data(y_test, y_prob):
    y_prob = np.asarray(y_prob)

    if y_prob.ndim == 2:
        positive_prob = y_prob[:, 1]
    else:
        positive_prob = y_prob

    fpr, tpr, _ = roc_curve(y_test, positive_prob)
    roc_auc = auc(fpr, tpr)

    return pd.DataFrame({
        "fpr": fpr,
        "tpr": tpr,
        "auc": roc_auc,
    })


def plot_roc(classifier_data):
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        classifier_data["fpr"],
        classifier_data["tpr"],
        label=f'Classifier (AUC = {classifier_data["auc"].iloc[0]:.2f})',
    )

    ax.plot(
        [0, 1],
        [0, 1],
        color="navy",
        lw=2,
        linestyle="--",
        label="Random",
    )

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig


def scatter_by_group(df, group_var, title):
    numeric_cols = (
        df.select_dtypes(include="number")
        .drop(columns=[group_var], errors="ignore")
        .columns.tolist()
    )

    if len(numeric_cols) < 2:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(
            0.5, 0.5,
            "Not enough continuous variables for scatterplots",
            ha="center",
            va="center",
            fontsize=14,
        )
        fig.suptitle(title)
        return fig

    pairs = list(combinations(numeric_cols, 2))
    n = len(pairs)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5 * ncols, 4 * nrows),
        squeeze=False,
    )

    axes = axes.flatten()
    markers = ["o", "s", "^", "D", "v", "P"]
    colours = plt.cm.tab10.colors
    groups = df[group_var].dropna().unique()

    for ax, (x, y) in zip(axes, pairs):
        for i, group in enumerate(groups):
            group_df = df[df[group_var] == group]
            ax.scatter(
                group_df[x],
                group_df[y],
                label=str(group),
                marker=markers[i % len(markers)],
                color=colours[i % len(colours)],
                alpha=0.7,
            )

        ax.set_xlabel(x)
        ax.set_ylabel(y)

    for ax in axes[len(pairs):]:
        ax.remove()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    fig.suptitle(title, fontsize=16)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    return fig
