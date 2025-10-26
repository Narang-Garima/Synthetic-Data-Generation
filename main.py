# main.py

import os
from part1.eda_module_task1 import run_eda_pipeline
from part1.classical_synth_module_task2 import run_classical_synth_pipeline
from part1.task3_4_advanced_sdv import run_advanced_sdv_pipeline


# ----------------------------
# Paths
# ----------------------------
DATA_PATH = os.path.join("data", "HealthInsurance.csv")
METADATA_PATH = os.path.join("data", "HealthInsurance_single_metadata.json")
OUTPUT_DIR = "outputs"

EDA_DIR = os.path.join(OUTPUT_DIR, "eda_results")
CLASSIC_SYNTH_DIR = os.path.join(OUTPUT_DIR, "classic_synth")
ADVANCED_SYNTH_DIR = os.path.join(OUTPUT_DIR, "advanced_sdv")
TARGET_COL = "insurance"


# ----------------------------
# Run Task 1: EDA
# ----------------------------
print("\n=== Running Task 1: EDA ===")
df, metadata, sensitive_cols = run_eda_pipeline(
    data_path=DATA_PATH,
    metadata_path=METADATA_PATH,
    save_dir=EDA_DIR
)
print(f"Sensitive columns detected: {sensitive_cols}")


# ----------------------------
# Run Task 2: Classical Synthetic Data Generation
# ----------------------------
print("\n=== Running Task 2: Classical Synthetic Data Generation ===")
synthetic_dfs, numeric_summary, cat_summary = run_classical_synth_pipeline(
    data_path=DATA_PATH,
    output_dir=CLASSIC_SYNTH_DIR
)



# ----------------------------
# Run Task 3: Advanced SDV Synthetic Data Generation
# ----------------------------
print("\n=== Running Task 3: Advanced SDV Synthetic Data Generation ===")
all_reports = run_advanced_sdv_pipeline(
    real_csv=DATA_PATH,
    metadata_json=METADATA_PATH,
    save_dir=ADVANCED_SYNTH_DIR,
    target_col=TARGET_COL
)

print("\n=== Pipeline Complete ===")

