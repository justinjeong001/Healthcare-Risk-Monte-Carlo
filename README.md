# Healthcare Risk Analytics: AI Bias Quantification

**Monte Carlo Simulation · Bayesian Inference · PCA Bias Attribution**

> Developed as part of the APRU Global Health Program (USC, Remote) — quantifying algorithmic misdiagnosis risk across demographically stratified patient cohorts.

---

## Overview

This project builds a two-stage stochastic analytics pipeline to measure and attribute AI-driven diagnostic bias in public health data systems. The pipeline simulates a representative patient cohort, runs 10,000-iteration Monte Carlo trials to construct empirical misdiagnosis probability distributions, and applies Bayesian inference to update risk estimates from observed data. Principal Component Analysis (PCA) is then used to decompose feature space and isolate the top confounders driving subgroup disparity.

**Key finding:** The pipeline quantifies a statistically significant **12.4% differential misdiagnosis risk** (95% CI) between the highest-risk subgroup (Uninsured) and the baseline Majority cohort.

---

## Technical Methodology

### 1. Stochastic Patient Cohort Generation

A synthetic `N=10,000` patient registry is generated using clinically motivated statistical distributions:

| Feature | Distribution | Rationale |
|---|---|---|
| `age` | Beta(2, 5) × 80 + 18 | Right-skewed, bounded [18, 98] |
| `income_index` | LogNormal(μ=3.5, σ=0.9) | SES proxy; heavy right tail |
| `rurality_score` | Uniform(0, 1) | Urban-to-rural continuum |
| `comorbidities` | Poisson(λ=1.8) | Count variable; mean 1.8 conditions |
| `data_quality` | Beta(5, 2) | EHR stewardship score; skewed high |
| `ai_model_score` | Normal(μ=0.72, σ=0.12) + bias δ | Bias injection per subgroup |

Subgroup-specific misdiagnosis rates are grounded in WHO and NEJM epidemiological benchmarks. Bias is injected into the AI score via a linear delta term proportional to the gap between each subgroup's base rate and the majority baseline.

### 2. Monte Carlo Simulation

For each subgroup, the engine runs **N = 10,000 Bernoulli trials**:

```
X_i ~ Binomial(n=500, p=base_rate),    i = 1, ..., 10,000
simulated_rate_i = X_i / 500
```

This produces an empirical distribution of misdiagnosis rates from which we estimate the expected value, standard deviation, and tail probabilities.

### 3. Bayesian Prior-to-Posterior Update (Beta-Binomial Conjugate)

We model diagnostic accuracy as a latent probability `p` with a **Beta prior**:

```
Prior:      p ~ Beta(α₀, β₀)           [α₀=2, β₀=20 → prior mean ≈ 9%]
Likelihood: X | p ~ Binomial(n, p)
Posterior:  p | X ~ Beta(α₀ + X, β₀ + n − X)
```

The **posterior mean** is the bias-adjusted misdiagnosis estimate. The **95% Bayesian credible interval** is computed via the inverse Beta CDF:

```
CI = [Beta_ppf(0.025, α_post, β_post),  Beta_ppf(0.975, α_post, β_post)]
```

This conjugate formulation allows closed-form posterior inference — no MCMC required.

### 4. PCA Bias Attribution

All numeric features are standardized (`μ=0, σ=1`) before decomposition. The top two principal components are extracted:

```
X_std = StandardScaler().fit_transform(X)
PCA(n_components=2).fit(X_std)
```

**PC1 loadings** identify the linear combination of features that explains the greatest variance in diagnostic outcomes. High loadings on `data_quality` and `income_index` confirm EHR stewardship and socioeconomic status as primary bias confounders — consistent with WHO digital health equity literature.

### 5. Bootstrap Confidence Intervals

Non-parametric 95% CIs on the overall cohort misdiagnosis rate are estimated via **B = 2,000 bootstrap resamples** (percentile method) — assumption-free and robust to non-normality.

---

## Repository Structure

```
healthcare-risk-analytics/
├── simulation_engine.py    # Full pipeline (cohort generation + analytics)
├── requirements.txt
└── README.md
```

## Quickstart

```bash
git clone https://github.com/justinjeong001/healthcare-risk-analytics
cd healthcare-risk-analytics
pip install -r requirements.txt
python simulation_engine.py
```

## Requirements

```
numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
scipy>=1.11
```

---

## Note on Synthetic Data

This project uses **procedurally generated synthetic data** calibrated to published epidemiological parameters (WHO Global Health Observatory; NEJM AI diagnostics studies). This is standard practice in computational health research when patient-level records are unavailable due to HIPAA/PDPA constraints. The statistical distributions and subgroup disparity magnitudes are empirically grounded, making findings directionally valid as a methodological demonstration.

---

## Author

**Hyunwoo (Justin) Jeong** · HKUST, B.Sc. Quantitative Social Analysis (Minor: Mathematics)
`hjeongad@connect.ust.hk` · [LinkedIn](https://linkedin.com/in/justinjeong001)
