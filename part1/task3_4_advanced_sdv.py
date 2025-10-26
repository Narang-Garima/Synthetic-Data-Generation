# task3_advanced_sdv.py

import pandas as pd
import os
import numpy as np
from sdv.metadata import Metadata
from sdv.single_table import GaussianCopulaSynthesizer, CTGANSynthesizer
from scipy.stats import ks_2samp
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt

# ----------------------------
# SDV Synthetic Data Generation
# ----------------------------
def generate_sdv_models(real_df, metadata_path, save_dir):
    """Train multiple SDV models (CTGAN, GaussianCopula, CopulaGAN, TVAE)."""
    os.makedirs(save_dir, exist_ok=True)
    metadata = Metadata.load_from_json(metadata_path)

    models = {
        "GaussianCopula": GaussianCopulaSynthesizer(metadata),
        "CTGAN": CTGANSynthesizer(metadata)
    }

    synthetic_data = {}

    for name, model in models.items():
        print(f"\n🔹 Training {name} model...")
        model.fit(real_df)
        synth_df = model.sample(num_rows=len(real_df))
        synth_df.to_csv(f"{save_dir}/{name}_synthetic.csv", index=False)
        synthetic_data[name] = synth_df
        print(f"{name} synthetic dataset saved to {save_dir}/{name}_synthetic.csv")

    return synthetic_data



# ----------------------------
# Statistical & Privacy Evaluation
# ----------------------------
def evaluate_synthetic(real, synthetic, target_col):
    """
    Evaluate statistical similarity, correlation difference, and privacy metrics.
    """
    numeric_cols = real.select_dtypes(include='number').columns
    
    # KS Test (numeric columns)
    ks_results = {col: ks_2samp(real[col], synthetic[col]) for col in numeric_cols}
    ks_df = pd.DataFrame({k: {'KS_stat': v[0], 'p_value': v[1]} for k, v in ks_results.items()}).T

    # Correlation difference
    corr_diff = (real[numeric_cols].corr() - synthetic[numeric_cols].corr()).abs()

    # Privacy: duplicate rows & nearest neighbor distance
    duplicates = pd.merge(real, synthetic, how='inner')
    nbrs = NearestNeighbors(n_neighbors=1).fit(real[numeric_cols])
    distances, _ = nbrs.kneighbors(synthetic[numeric_cols])

    report = {
        "KS_mean": ks_df["KS_stat"].mean(),
        "Duplicates": len(duplicates),
        "Avg_NN_dist": distances.mean(),
        "Min_NN_dist": distances.min()
    }

    return ks_df, corr_diff, report

# ----------------------------
# Utility Evaluation (TSTR/TRTS)
# ----------------------------
def evaluate_synthetic_models(real, synthetic, target_col):
    """
    Evaluate synthetic data using multiple ML models for TSTR/TRTS.
    """
    X_real, y_real = real.drop(columns=[target_col]), real[target_col]
    X_syn, y_syn = synthetic.drop(columns=[target_col]), synthetic[target_col]

    # Convert categorical variables to numeric using one-hot encoding
    X_real = pd.get_dummies(X_real, drop_first=True)
    X_syn = pd.get_dummies(X_syn, drop_first=True)
    X_syn = X_syn.reindex(columns=X_real.columns, fill_value=0)
    X_real = X_real.reindex(columns=X_syn.columns, fill_value=0)

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42)
    }

    results = []

    for name, model in models.items():
        # TSTR: Train synthetic -> Test real
        model.fit(X_syn, y_syn)
        y_pred_real = model.predict(X_real)
        acc_tstr = accuracy_score(y_real, y_pred_real)
        f1_tstr = f1_score(y_real, y_pred_real, average='weighted')

        # TRTS: Train real -> Test synthetic
        model.fit(X_real, y_real)
        y_pred_syn = model.predict(X_syn)
        acc_trts = accuracy_score(y_syn, y_pred_syn)
        f1_trts = f1_score(y_syn, y_pred_syn, average='weighted')

        results.append({
            "Model": name,
            "TSTR Accuracy": acc_tstr,
            "TSTR F1": f1_tstr,
            "TRTS Accuracy": acc_trts,
            "TRTS F1": f1_trts
        })

    results_df = pd.DataFrame(results)
    return results_df

# ----------------------------
# PCA  Visualization
# ----------------------------
def pca_visualization(real, synthetic, model_name, save_dir):
    """Perform PCA on real vs synthetic and compare explained variance + scatter."""
    numeric_cols = real.select_dtypes(include='number').columns
    scaler = StandardScaler()

    X_real_scaled = scaler.fit_transform(real[numeric_cols])
    X_syn_scaled = scaler.transform(synthetic[numeric_cols])

    pca = PCA(n_components=2, random_state=42)
    real_pca = pca.fit_transform(X_real_scaled)
    synth_pca = pca.transform(X_syn_scaled)

    # Explained variance ratio comparison
    explained_var = pca.explained_variance_ratio_

    # Plot PCA scatter comparison
    plt.figure(figsize=(7, 5))
    plt.scatter(real_pca[:, 0], real_pca[:, 1], alpha=0.5, label="Real", s=30)
    plt.scatter(synth_pca[:, 0], synth_pca[:, 1], alpha=0.5, label="Synthetic", s=30)
    plt.title(f"PCA Comparison - {model_name}")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{model_name}_PCA_comparison.png")
    plt.close()

    return explained_var

# ==========================================================
# RUN FUNCTION (PIPELINE)
# ==========================================================
def run_advanced_sdv_pipeline(real_csv, metadata_json, save_dir, target_col):
    """Full advanced SDV + evaluation pipeline for multiple models."""
    os.makedirs(save_dir, exist_ok=True)
    real_df = pd.read_csv(real_csv)
    synthetic_data = generate_sdv_models(real_df, metadata_json, save_dir)

    all_reports = {}

    for name, synth_df in synthetic_data.items():
        print(f"\nEvaluating synthetic dataset from {name}...")

        # --- Stats + Privacy ---
        ks_df, corr_diff, stat_priv_report = evaluate_synthetic(real_df, synth_df, target_col)

        # --- PCA Visualization ---
        explained_var = pca_visualization(real_df, synth_df, name, save_dir)

        # --- Utility ---
        util_report = evaluate_synthetic_models(real_df, synth_df, target_col)

        # --- Save summary ---
        all_reports[name] = {
            "Stats_Privacy": stat_priv_report,
            "Explained_Variance": explained_var.tolist(),
            "Utility": util_report
        }

        print(f"\n{name} Summary Report:")
        print(stat_priv_report)
        print(f"PCA Explained Variance: {explained_var}")
        print(util_report)
        print("-" * 80)

    return all_reports