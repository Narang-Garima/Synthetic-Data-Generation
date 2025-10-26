# eda_module.py

import os
import math
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, pointbiserialr, f_oneway
from sdv.metadata import Metadata

# ---------------------------------------------------------------------
# Load dataset
# ---------------------------------------------------------------------
def load_data(data_path: str) -> pd.DataFrame:
    """Load dataset from given path."""
    df = pd.read_csv(data_path)
    print(f"Data loaded successfully. Shape: {df.shape}")
    return df


# ---------------------------------------------------------------------
# Create metadata
# ---------------------------------------------------------------------
def create_metadata(df: pd.DataFrame, output_path: str):
    """Generate and save SDV metadata for dataset."""
    
    if os.path.exists(output_path):
        print(f"Metadata file {output_path} already exists. Loading existing metadata.")
        metadata= Metadata.load_from_json(output_path)
    else:
        metadata = Metadata.detect_from_dataframe(data=df)
        metadata.save_to_json(output_path)
        print(f"Metadata saved to {output_path}")
    return metadata


# ---------------------------------------------------------------------
# Identify column types
# ---------------------------------------------------------------------
def get_column_types(df: pd.DataFrame):
    """Return lists of numeric and categorical columns."""
    num_cols = df.select_dtypes(include=['number']).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    print(f"Numeric columns: {num_cols}")
    print(f"Categorical columns: {cat_cols}")
    return num_cols, cat_cols


# ---------------------------------------------------------------------
# Identify sensitive columns
# ---------------------------------------------------------------------
def detect_sensitive_columns(df: pd.DataFrame) -> list:
    """Heuristically detect privacy-sensitive columns."""
    sensitive_cols = []
    for col in df.columns:
        if df[col].nunique() == len(df):  # unique → likely ID
            sensitive_cols.append(col)
        elif col.lower() in ['age', 'gender', 'health', 'insurance', 'married', 'ethnicity', 'limit']:
            sensitive_cols.append(col)
    print("Potentially sensitive columns:", sensitive_cols)
    return sensitive_cols


# ---------------------------------------------------------------------
# Univariate plots
# ---------------------------------------------------------------------
def plot_univariate(df: pd.DataFrame, num_cols: list, cat_cols: list,save_dir):
    """Plot histograms for numerical and bar plots for categorical features."""
    # Numeric
    cols_per_row = 3
    rows = math.ceil(len(num_cols) / cols_per_row)
    fig, axes = plt.subplots(rows, cols_per_row, figsize=(cols_per_row * 5, rows * 4))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        sns.histplot(df[col], kde=True, bins=10, color='skyblue', ax=axes[i])
        axes[i].set_title(f'Histogram of {col}')
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/Univariate_Numeric.png")
    plt.close()

    # Categorical
    cols_per_row = 3
    rows = math.ceil(len(cat_cols) / cols_per_row)
    fig, axes = plt.subplots(rows, cols_per_row, figsize=(cols_per_row * 5, rows * 4))
    axes = axes.flatten()
    for i, col in enumerate(cat_cols):
        counts = df[col].value_counts()
        axes[i].bar(counts.index, counts.values, color='skyblue')
        axes[i].set_title(f'Bar plot of {col}')
        axes[i].tick_params(axis='x', rotation=45)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Univariate_Categorical.png"))
    plt.close(fig)


# ---------------------------------------------------------------------
# Correlations and associations
# ---------------------------------------------------------------------
def compute_correlations(df: pd.DataFrame, num_cols: list, cat_cols: list,save_dir):
    """Compute and visualize numeric, binary, and categorical correlations."""
    # Numeric vs Numeric
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap="vlag", fmt=".2f", ax=ax)
    plt.title("Numeric Features Correlation")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Numeric_Correlation.png"))
    plt.close(fig)

    # Binary vs Numeric
    binary_cols = [col for col in cat_cols if df[col].nunique() == 2]
    df_bin = pd.DataFrame()
    for col in binary_cols:
        if set(df[col].unique()) == set(['yes', 'no']):
            df_bin[col] = df[col].map({'no': 0, 'yes': 1})
        else:
            vals = df[col].dropna().unique()
            df_bin[col] = df[col].map({vals[0]: 0, vals[1]: 1})

    for b_col in binary_cols:
        for n_col in num_cols:
            corr, p_val = pointbiserialr(df_bin[b_col], df[n_col])
            print(f"{b_col} vs {n_col}: r={corr:.3f}, p={p_val:.3f}")

    # Categorical vs Categorical (Cramér’s V)
    def cramers_v(x, y):
        confusion_matrix = pd.crosstab(x, y)
        chi2 = chi2_contingency(confusion_matrix)[0]
        n = confusion_matrix.sum().sum()
        phi2 = chi2 / n
        r, k = confusion_matrix.shape
        return np.sqrt(phi2 / min(k - 1, r - 1))

    cramers_results = pd.DataFrame(index=cat_cols, columns=cat_cols)
    for i in cat_cols:
        for j in cat_cols:
            cramers_results.loc[i, j] = cramers_v(df[i], df[j])
    cramers_results = cramers_results.astype(float)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cramers_results, annot=True, cmap="vlag", fmt=".2f", ax=ax)
    plt.title("Cramér's V Associations")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Categorical_CramersV.png"))
    plt.close(fig)

    # Categorical vs Numeric (ANOVA)
    multi_cat_cols = [c for c in cat_cols if df[c].nunique() > 2]
    for c_col in multi_cat_cols:
        for n_col in num_cols:
            groups = [df[n_col][df[c_col] == cat] for cat in df[c_col].unique()]
            f_stat, p_val = f_oneway(*groups)
            print(f"ANOVA: {c_col} vs {n_col} → F={f_stat:.2f}, p={p_val:.3f}")


# ---------------------------------------------------------------------
# Missing values and outliers
# ---------------------------------------------------------------------
def check_missing_outliers(df: pd.DataFrame, num_cols: list, save_dir):
    """Print missing values and plot outliers."""
    missing = df.isna().mean().sort_values(ascending=False)
    print("\nMissingness:\n", missing[missing > 0])
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(x=df[num_cols[0]], ax=ax)  # example for first numeric col
    plt.title("Outlier Check")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "Outlier_Check.png"))
    plt.close(fig)


# ---------------------------------------------------------------------
# Main EDA pipeline
# ---------------------------------------------------------------------
def run_eda_pipeline(data_path: str, metadata_path: str, save_dir: str = "../outputs/eda_results"):
    os.makedirs(save_dir, exist_ok=True)
    df = load_data(data_path)
    metadata = create_metadata(df, metadata_path)
    num_cols, cat_cols = get_column_types(df)
    sensitive = detect_sensitive_columns(df)
    
    # Save numeric & categorical summaries
    df[num_cols].describe().to_csv(os.path.join(save_dir, "numeric_summary.csv"))
    df[cat_cols].describe().to_csv(os.path.join(save_dir, "categorical_summary.csv"))
    
    plot_univariate(df, num_cols, cat_cols, save_dir)
    compute_correlations(df, num_cols, cat_cols, save_dir)
    check_missing_outliers(df, num_cols, save_dir)
    
    return df, metadata, sensitive


"""
if __name__ == "__main__":
    data_path = r"../data/HealthInsurance.csv"
    metadata_path = r"../data/HealthInsurance_single_metadata.json"
    run_eda_pipeline(data_path, metadata_path)
"""