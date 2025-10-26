# classical_synth_module.py

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from faker import Faker

# ---------------------------------------------------------------------
# Load Real Dataset
# ---------------------------------------------------------------------
def load_real_data(data_path: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    if "rownames" in df.columns:
        df = df.drop(columns="rownames")
    print(f"Loaded real dataset. Shape: {df.shape}")
    return df

# ---------------------------------------------------------------------
# Bootstrapping
# ---------------------------------------------------------------------
def bootstrap_synthetic(df: pd.DataFrame) -> pd.DataFrame:
    synthetic_df = df.sample(n=len(df), replace=True, random_state=42)
    print("Bootstrap synthetic data created.")
    return synthetic_df

# ---------------------------------------------------------------------
# Noise Injection
# ---------------------------------------------------------------------
def noise_injection_synthetic(df: pd.DataFrame, noise_level: float = 0.1) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=['number']).columns
    synthetic_df = df.copy()
    for col in numeric_cols:
        std = df[col].std()
        synthetic_df[col] += np.random.normal(0, noise_level * std, size=len(df))
        synthetic_df[col] = synthetic_df[col].clip(df[col].min(), df[col].max())
    print("Noise-injected synthetic data created.")
    return synthetic_df

# ---------------------------------------------------------------------
# Rule-Based Generation
# ---------------------------------------------------------------------
def rule_based_synthetic(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    num_cols = df.select_dtypes(include=['number']).columns.tolist()

    # Marginal probabilities
    def calc_prob(series): return series.value_counts(normalize=True).to_dict()

    # Build probability maps
    probs = {col: calc_prob(df[col]) for col in cat_cols}

    # Conditional tables
    edu_insurance_ct = pd.crosstab(df['education'], df['insurance'], normalize='index')
    edu_health_ct = pd.crosstab(df['education'], df['health'], normalize='index')

    # Generate synthetic dataset
    rule_df = pd.DataFrame()
    rule_df['married'] = np.random.choice(list(probs['married'].keys()), size=n, p=list(probs['married'].values()))

    # Age and Family based on married correlation
    age_values, family_values = [], []
    for m in rule_df['married']:
        age_mu = df.loc[df['married'] == m, 'age'].mean()
        fam_mu = df.loc[df['married'] == m, 'family'].mean()
        age_values.append(np.random.normal(age_mu, df['age'].std()))
        family_values.append(np.random.normal(fam_mu, df['family'].std()))

    rule_df['age'] = np.round(age_values).astype(int)
    rule_df['family'] = np.round(family_values).astype(int)

    # Independent categorical sampling
    for col in ['region', 'ethnicity', 'selfemp', 'limit', 'gender', 'education']:
        rule_df[col] = np.random.choice(list(probs[col].keys()), size=n, p=list(probs[col].values()))

    # Conditional sampling
    rule_df['insurance'] = [
        np.random.choice(edu_insurance_ct.columns, p=edu_insurance_ct.loc[e].values) for e in rule_df['education']
    ]
    rule_df['health'] = [
        np.random.choice(edu_health_ct.columns, p=edu_health_ct.loc[e].values) for e in rule_df['education']
    ]

    # Clip numeric values
    rule_df['age'] = rule_df['age'].clip(df['age'].min(), df['age'].max())
    rule_df['family'] = rule_df['family'].clip(df['family'].min(), df['family'].max())

    print("Rule-based synthetic data created.")
    return rule_df

# ---------------------------------------------------------------------
# Helper: Safe Filenames
# ---------------------------------------------------------------------
def safe_filename(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name)

# ---------------------------------------------------------------------
# Comparison: Numeric Features
# ---------------------------------------------------------------------
def compare_numeric_features(real, synthetic, col, method_name, save_dir, color_idx=0):
    pastel_colors = ['#A8D5BA', '#F8B195', '#F6E2B3', '#C3AED6', '#FFD6A5']
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))

    sns.histplot(real[col], color=pastel_colors[0], label='Real', kde=True, stat='density', bins=20, alpha=0.6, ax=axes[0])
    sns.histplot(synthetic[col], color=pastel_colors[color_idx], label=method_name, kde=True, stat='density', bins=20, alpha=0.6, ax=axes[0])
    axes[0].set_title('Histogram')
    axes[0].legend()

    xs = np.linspace(real[col].min(), real[col].max(), 200)
    axes[1].plot(xs, gaussian_kde(real[col])(xs), label='Real', color=pastel_colors[0])
    axes[1].plot(xs, gaussian_kde(synthetic[col])(xs), label=method_name, color=pastel_colors[color_idx])
    axes[1].set_title('Density')
    axes[1].legend()

    stats_df = pd.DataFrame({'Real': real[col].describe(), method_name: synthetic[col].describe()})
    axes[2].axis('off')
    table = axes[2].table(cellText=stats_df.round(2).values, colLabels=stats_df.columns, rowLabels=stats_df.index, loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    plt.suptitle(f'Comparison: {col} ({method_name} vs Real)')
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    filename = f"{safe_filename(col)}_{safe_filename(method_name)}_comparison.png"
    full_path = os.path.join(save_dir, filename)
    plt.savefig(full_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved numeric comparison: {full_path}")

# ---------------------------------------------------------------------
# Comparison: Categorical Features
# ---------------------------------------------------------------------
def compare_categorical_features(real, synthetic_dfs, cat_cols, save_dir):
    pastel_colors = ['#A8D5BA', '#F8B195', '#F6E2B3', '#C3AED6', '#FFD6A5']
    os.makedirs(save_dir, exist_ok=True)
    for col in cat_cols:
        real_prop = real[col].value_counts(normalize=True)
        df_plot = pd.DataFrame({'Real': real_prop})
        for name, syn_df in synthetic_dfs.items():
            df_plot[name] = syn_df[col].value_counts(normalize=True).reindex(real_prop.index).fillna(0)
        fig, ax = plt.subplots(figsize=(7, 4))
        df_plot.plot(kind='bar', color=pastel_colors[:len(df_plot.columns)], alpha=0.7, ax=ax)
        plt.title(f"{col} (Real vs Synthetic)")
        plt.ylabel("Proportion")
        plt.tight_layout()
        filename = f"{safe_filename(col)}_categorical_comparison.png"
        full_path = os.path.join(save_dir, filename)
        plt.savefig(full_path, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved categorical comparison: {full_path}")

# ---------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------
def summarize_numeric_features(real, synthetic_dfs, num_cols):
    summary = []
    for col in num_cols:
        record = {'Feature': col}
        record.update({f'Real_{stat}': val for stat, val in real[col].describe().items()})
        for name, syn_df in synthetic_dfs.items():
            record.update({f'{name}_{stat}': val for stat, val in syn_df[col].describe().items()})
        summary.append(record)
    return pd.DataFrame(summary)

def summarize_categorical_features(real, synthetic_dfs, cat_cols):
    summary = {}
    for col in cat_cols:
        df = pd.DataFrame({'Real': real[col].value_counts(normalize=True)})
        for name, syn_df in synthetic_dfs.items():
            df[name] = syn_df[col].value_counts(normalize=True).reindex(df.index).fillna(0)
        summary[col] = df
    return summary

# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------
def run_classical_synth_pipeline(data_path: str, output_dir: str = "../data/generated_synthetic_data/", plot_dir: str = "../outputs/synth_comparisons/"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)
    
    real_df = load_real_data(data_path)
    num_cols = real_df.select_dtypes(include=['number']).columns.tolist()
    cat_cols = real_df.select_dtypes(include=['object', 'category']).columns.tolist()

    # Generate synthetic datasets
    bootstrap_df = bootstrap_synthetic(real_df)
    noise_df = noise_injection_synthetic(real_df)
    rule_df = rule_based_synthetic(real_df)

    # Save outputs
    bootstrap_df.to_csv(os.path.join(output_dir, "bootstrap_synthetic.csv"), index=False)
    noise_df.to_csv(os.path.join(output_dir, "noise_injected_synthetic.csv"), index=False)
    rule_df.to_csv(os.path.join(output_dir, "rule_based_synthetic.csv"), index=False)

    synthetic_dfs = {"Bootstrap": bootstrap_df, "Noise": noise_df, "Rule": rule_df}

    # Compare and summarize
    for name, syn_df in synthetic_dfs.items():
        for idx, col in enumerate(num_cols):
            compare_numeric_features(real_df, syn_df, col, method_name=name, save_dir=plot_dir, color_idx=idx % 5)

    compare_categorical_features(real_df, synthetic_dfs, cat_cols, save_dir=plot_dir)

    numeric_summary = summarize_numeric_features(real_df, synthetic_dfs, num_cols)
    print("\n=== Numeric Summary ===")
    print(numeric_summary)

    cat_summary = summarize_categorical_features(real_df, synthetic_dfs, cat_cols)
    print("\n=== Categorical Summary ===")
    for col, df in cat_summary.items():
        print(f"\nFeature: {col}")
        print(df)

    print("Classical synthetic data generation completed.")
    return synthetic_dfs, numeric_summary, cat_summary

"""
if __name__ == "__main__":
    run_classical_synth_pipeline("../data/HealthInsurance.csv")
"""
