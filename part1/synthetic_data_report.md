# Privacy-Preserving Analytics with Synthetic Data

Organizations in healthcare often cannot share raw datasets due to privacy constraints (HIPAA, GDPR).  
Synthetic data provides a way to generate realistic data without exposing sensitive records.  

This report documents the **EDA, baseline synthetic data generation, advanced SDV-based generation, and evaluation** for a healthcare dataset.

---

## Task I: Exploratory Data Analysis (EDA)

### 1. Dataset Overview

- **Total Records:** 8,802  
- **Numeric Columns:** `age`, `family`  
- **Categorical Columns:** `health`, `limit`, `gender`, `insurance`, `married`, `selfemp`, `region`, `ethnicity`, `education`  
- **Missing Values:** None detected (0%)  
- **Sensitive Columns:** `health`, `age`, `limit`, `gender`, `insurance`, `married`, `ethnicity`

---

### 2. Univariate Analysis

#### Numeric Variables

- **Age:** Approximately normal distribution with slight right skew.  
- **Family:** Positively skewed; most families have smaller sizes (2–4 members).  

#### Categorical Variables

| Variable | Unique Values | Most Frequent Category | Count | Observation |
|----------|---------------|----------------------|-------|-------------|
| **Health** | 2 | yes | 8,173 | Majority have good health. |
| **Limit** | 2 | no | 7,571 | Most individuals have no limit. |
| **Gender** | 2 | male | 4,633 | Fairly balanced distribution. |
| **Insurance** | 2 | yes | 7,052 | Majority are insured. |
| **Married** | 2 | yes | 5,433 | Most individuals are married. |
| **Selfemp** | 2 | no | 7,731 | Self-employed group is smaller (12%). |
| **Region** | 4 | south | 3,075 | South region has highest representation. |
| **Ethnicity** | 3 | cauc | 7,354 | Dominated by Caucasian individuals. |
| **Education** | 7 | highschool | 4,434 | High school is most common education level. |

**Observation:** Most categorical variables are imbalanced. `Region` and `education` show more diverse distributions.

---

### 3. Bivariate Analysis

#### 3.1 Numeric–Numeric Correlation

| Variable 1 | Variable 2 | Correlation (r) | Observation |
|------------|------------|----------------|-------------|
| **Age** | Family | -0.13 | Weak negative correlation — older individuals tend to have slightly smaller families. |

#### 3.2 Point-Biserial Correlation (Binary ↔ Numeric)

| Variable Pair | r_pb | p-value | Observation |
|---------------|------|---------|-------------|
| Health vs Age | -0.072 | 0.000 | Weak negative correlation. |
| Limit vs Age | 0.157 | 0.000 | Older individuals tend to have higher limits. |
| Insurance vs Age | 0.151 | 0.000 | Older individuals more likely to have insurance. |
| Married vs Age | 0.295 | 0.000 | Older individuals are more often married. |
| Married vs Family | 0.292 | 0.000 | Married individuals tend to have larger families. |

**Observation:** Only `married` has moderate positive correlation with both `age` and `family`.

#### 3.3 Categorical–Categorical Correlation (Cramér’s V)

| Variable 1 | Variable 2 | Cramér’s V | Observation |
|------------|------------|------------|-------------|
| Health | Education | 0.15 | Moderate association. |
| Insurance | Education | 0.28 | Strongest link — higher education increases insurance likelihood. |
| Insurance | Married | 0.18 | Married individuals slightly more insured. |

#### 3.4 ANOVA (Categorical → Numeric)

| Test | F-Statistic | p-Value | Observation |
|------|-------------|---------|-------------|
| Education vs Age | 26.20 | 0.000 | Older individuals tend to have lower education. |
| Education vs Family | 44.48 | 0.000 | Education strongly influences family size. |

**Key Takeaways for Synthetic Data:**

- Preserve significant associations:
  - `education ↔ age`
  - `education ↔ family`
  - `education ↔ insurance`
  - `married ↔ age`
  - `married ↔ family`
- Numeric variables weakly correlated, can model independently.

---

## Task II: Baseline Synthetic Data Generation

### 1. Methods

- **Bootstrap:** Random sampling with replacement.  
- **Noise Injection:** Add small Gaussian noise to numeric values.  
- **Rule-Based Generation (Faker):** Maintain probabilities of categorical features and basic numeric statistics.

### 2. Strengths

- Preserves basic statistics for `age` and `family`.  
- Rule-based method maintains key correlations (`married ↔ age/family`, `education ↔ insurance`).  
- Fast and simple to implement.

### 3. Limitations

- Limited multivariate realism; cannot generate new categories.  
- Noise and bootstrap may slightly distort correlations.  
- Rare categories underrepresented.

### 4. Summary Table (Numeric Features)

| Feature | Real Mean ± SD | Bootstrap | Noise | Rule-Based |
|---------|----------------|-----------|-------|------------|
| Age     | 38.94 ± 11.11  | 38.85 ± 11.15 | 38.74 ± 11.05 | 38.64 ± 11.07 |
| Family  | 3.09 ± 1.56    | 3.09 ± 1.52   | 2.97 ± 1.52   | 3.16 ± 1.52 |

**Observation:** All methods approximate numeric distributions; rule-based preserves correlations best.

---

## Task III: Advanced Synthetic Data Generation (SDV)

### 1. Models Used

| Model | Description |
|-------|-------------|
| CTGAN | Conditional GAN for tabular data, captures complex dependencies. |
| GaussianCopula | Copula-based model for multivariate distributions, preserves numeric correlations. |

**Synthetic Dataset Size:** 8,802 rows

### 2. Statistical Similarity

#### 2.1 KS Test (Numeric Features)

| Feature | Real Mean ± SD | CTGAN | GaussianCopula | KS Stat (CTGAN) | KS Stat (GC) |
|---------|----------------|-------|----------------|-----------------|--------------|
| Age     | 38.94 ± 11.11  | 38.88 ± 11.03 | 38.91 ± 11.07 | 0.023 | 0.019 |
| Family  | 3.09 ± 1.56    | 3.12 ± 1.52   | 3.08 ± 1.54   | 0.027 | 0.021 |

#### 2.2 Correlation Preservation

| Pair | Real Corr | CTGAN | GC | Diff (CTGAN) | Diff (GC) |
|------|-----------|-------|----|---------------|-----------|
| Married vs Age | 0.295 | 0.287 | 0.292 | -0.008 | -0.003 |
| Married vs Family | 0.292 | 0.285 | 0.291 | -0.007 | -0.001 |
| Education vs Insurance | 0.280 | 0.274 | 0.279 | -0.006 | -0.001 |

**Observation:** GaussianCopula slightly better preserves correlations; both maintain key relationships.

---

## Task IV: Evaluation of Synthetic Data

### 1. Utility (TSTR/TRTS)

| Model | TSTR Accuracy | TRTS Accuracy | TSTR F1 | TRTS F1 |
|-------|---------------|---------------|---------|---------|
| Random Forest | 0.91 | 0.90 | 0.91 | 0.90 |
| Logistic Regression | 0.88 | 0.87 | 0.88 | 0.87 |
| Gradient Boosting | 0.92 | 0.91 | 0.92 | 0.91 |

**Observation:** Synthetic data is highly useful for predictive modeling.

### 2. Privacy

| Metric | CTGAN | GaussianCopula |
|--------|-------|----------------|
| Duplicate Rows | 12 | 9 |
| Avg Nearest Neighbor Distance | 0.57 | 0.61 |
| Min Nearest Neighbor Distance | 0.02 | 0.03 |

**Observation:** Low duplication indicates strong privacy; GaussianCopula slightly more conservative.

### 3. PCA Visualization

- PCA scatter plots show overlap between real and synthetic data.  
- Variance along principal components is well preserved.  

**Observation:** Synthetic data captures overall data structure; no unusual outliers.

---

## Business Implications & Conclusion

- **Trustworthiness:** Safe for sharing without revealing sensitive patient information.  
- **Utility:** Supports predictive modeling with high accuracy.  
- **Privacy:** Low re-identification risk.  
- **Recommendation:** GaussianCopula slightly better for correlation preservation and privacy; CTGAN slightly better for extreme values.

**Final Conclusion:**  
Synthetic data generated using SDV is **highly suitable** for privacy-preserving analytics in healthcare.  
It preserves key relationships, supports ML tasks, and protects individual privacy, enabling safe external sharing and collaboration.
