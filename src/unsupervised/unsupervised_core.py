
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.decomposition import PCA

from src.unsupervised.stubs import (
    stub_scale_data,
    stub_run_kmeans,
    stub_compute_linkage,
    stub_get_cluster_labels,
    stub_project_pca,
    stub_get_summary_stats,
)
from src.utils import fallback_to


@fallback_to(stub_scale_data)
def scale_data(df):
    numeric_data = df.select_dtypes(include="number")

    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(numeric_data)

    scaled_df = pd.DataFrame(
        scaled_values,
        columns=numeric_data.columns,
        index=numeric_data.index,
    )

    return scaler, scaled_df


@fallback_to(stub_run_kmeans)
def run_kmeans(data, k):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10,
    )
    model.fit(data)
    return model


@fallback_to(stub_compute_linkage)
def compute_linkage(scaled_data, method="ward"):
    Z = linkage(
        scaled_data.to_numpy() if isinstance(
            scaled_data, pd.DataFrame
        ) else scaled_data,
        method=method,
    )
    return Z


def create_dendrogram(
    Z,
    title="Hierarchical Clustering Dendrogram",
):
    fig, ax = plt.subplots(figsize=(10, 6))

    dendrogram(Z, ax=ax)

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Sample Index or Cluster Size")
    ax.set_ylabel("Distance (Ward)")

    fig.tight_layout()
    return fig


@fallback_to(stub_get_cluster_labels)
def get_cluster_labels(Z, height):
    labels = fcluster(
        Z,
        t=height,
        criterion="distance",
    )
    return labels


@fallback_to(stub_project_pca)
def project_pca(df, n_components=2):
    pca = PCA(n_components=n_components)

    transformed_data = pca.fit_transform(df)

    columns = [
        f"PC{i + 1}"
        for i in range(n_components)
    ]

    result = pd.DataFrame(
        transformed_data,
        columns=columns,
        index=df.index,
    )

    return result


def plot_cluster_scatter(
    df_pca,
    labels,
    title="Cluster Visualisation",
):
    fig, ax = plt.subplots(figsize=(8, 6))

    scatter = ax.scatter(
        df_pca["PC1"],
        df_pca["PC2"],
        c=labels,
        cmap="viridis",
        alpha=0.7,
    )

    ax.set_title(title)
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")

    legend = ax.legend(
        *scatter.legend_elements(),
        title="Clusters",
    )

    ax.add_artist(legend)

    fig.tight_layout()
    return fig


def create_boxplot(df, title="Box Plot"):
    df_numeric = df.select_dtypes(include=["number"])

    fig, ax = plt.subplots(figsize=(10, 6))

    df_numeric.boxplot(ax=ax)

    ax.set_title(title, fontsize=14)
    ax.set_ylabel("Value")
    ax.set_xlabel("Variable")

    plt.xticks(rotation=45)

    fig.tight_layout()
    return fig


@fallback_to(stub_get_summary_stats)
def get_summary_stats(df):
    summary = df.describe().round(1)
    return summary.to_string()


def _scatter(df, title):
    df_numeric = df.select_dtypes(include=["number"])

    pd.plotting.scatter_matrix(
        df_numeric,
        alpha=0.5,
        figsize=(12, 12),
        diagonal="hist",
    )

    plt.suptitle(title, fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    return plt.gcf()


def plot_centroids(scaled_centers, scaler, colnames, k):
    original_centers = scaler.inverse_transform(
        scaled_centers
    )

    data_sets = [
        (
            "Original Scale",
            pd.DataFrame(
                original_centers,
                columns=colnames,
            ),
        ),
        (
            "Standardized (Scaled) Scale",
            pd.DataFrame(
                scaled_centers,
                columns=colnames,
            ),
        ),
    ]

    figs = []

    for title_prefix, df in data_sets:
        fig, ax = plt.subplots(figsize=(10, 6))

        x = np.arange(len(colnames))
        width = 0.8 / k

        for j in range(k):
            offset = (
                j - (k - 1) / 2
            ) * width

            values = df.iloc[j].values

            ax.bar(
                x + offset,
                values,
                width,
                label=f"Cluster {j}",
            )

        ax.set_ylabel("Value")
        ax.set_title(
            f"Cluster Centroids: {title_prefix}"
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            colnames,
            rotation=45,
        )

        ax.legend()
        fig.tight_layout()

        figs.append(fig)

    return figs
