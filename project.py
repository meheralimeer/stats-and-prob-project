
# ============================
# STATISTICS & PROBABILITY PROJECT
# ============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
from scipy import stats

# ----------------------------
# 1. LOAD DATASET
# ----------------------------
df = pd.read_csv("./dataset/Student_Performance.csv")

# Handle missing values
df = df.dropna()

# Ensure `final_grade` is numeric. If there are malformed strings, coerce them to NaN
# and drop those rows (they were causing the groupby mean to fail).
df['final_grade'] = pd.to_numeric(df['final_grade'], errors='coerce')
non_numeric = df['final_grade'].isna().sum()
if non_numeric > 0:
    print(f"Rows with non-numeric final_grade: {non_numeric}")

# If no valid numeric final_grade values remain, try to fall back to `overall_score` (if numeric)
valid_count = df['final_grade'].notna().sum()
if valid_count == 0:
    if 'overall_score' in df.columns and pd.api.types.is_numeric_dtype(df['overall_score']):
        print("No numeric final_grade values found — using `overall_score` as `final_grade`.")
        df['final_grade'] = df['overall_score'].astype(float)
    else:
        raise SystemExit("No numeric `final_grade` values and no numeric `overall_score` to fallback to. Aborting.")
else:
    # drop rows where final_grade could not be converted
    df = df.dropna(subset=['final_grade'])

# ----------------------------
# 2. POPULATION & SAMPLE
# ----------------------------
population_size = 10000  # assumed population
# recompute sample size after cleaning final_grade
sample_size = len(df)

print("Sample Size:", sample_size)

# ----------------------------
# 3. VARIABLES & DATA TYPES
# ----------------------------
print("\nData Types:\n")
print(df.dtypes)

# ----------------------------
# 4. DATA REPRESENTATION
# ----------------------------

# Directory to save plots
output_dir = Path("graphs_output")
output_dir.mkdir(parents=True, exist_ok=True)


# 4.1 BAR CHART (School Type Frequency)
school_counts = df['school_type'].value_counts()

plt.figure()
school_counts.plot(kind='bar')
plt.title("Bar Chart: School Type Distribution")
plt.xlabel("School Type")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(str(output_dir / "bar_school_type.png"))
if os.getenv('SHOW_PLOTS', '0') == '1':
    plt.show()
else:
    plt.close()

# 4.2 COMPOUND BAR CHART (Average Final Grade by School Type)
avg_grade_school = df.groupby('school_type')['final_grade'].mean()

plt.figure()
avg_grade_school.plot(kind='bar')
plt.title("Compound Bar Chart: Average Final Grade by School Type")
plt.xlabel("School Type")
plt.ylabel("Average Final Grade")
plt.tight_layout()
plt.savefig(str(output_dir / "compound_bar_school.png"))
if os.getenv('SHOW_PLOTS', '0') == '1':
    plt.show()
else:
    plt.close()

# 4.3 HISTOGRAM (Final Grade Distribution)
plt.figure()
plt.hist(df['final_grade'], bins=10)
plt.title("Histogram: Final Grade Distribution")
plt.xlabel("Final Grade")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(str(output_dir / "histogram_final_grade.png"))
if os.getenv('SHOW_PLOTS', '0') == '1':
    plt.show()
else:
    plt.close()

# 4.4 FREQUENCY POLYGON
freq, bins = np.histogram(df['final_grade'], bins=10)
midpoints = (bins[:-1] + bins[1:]) / 2

plt.figure()
plt.plot(midpoints, freq, marker='o')
plt.title("Frequency Polygon: Final Grade")
plt.xlabel("Final Grade")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(str(output_dir / "frequency_polygon.png"))
if os.getenv('SHOW_PLOTS', '0') == '1':
    plt.show()
else:
    plt.close()

# ----------------------------
# 5. CENTRAL TENDENCY
# ----------------------------
mean_grade = df['final_grade'].mean()
median_grade = df['final_grade'].median()
mode_grade = df['final_grade'].mode()[0]

print("\nCentral Tendency:")
print("Mean:", mean_grade)
print("Median:", median_grade)
print("Mode:", mode_grade)

# ----------------------------
# 6. DISPERSION
# ----------------------------
range_grade = df['final_grade'].max() - df['final_grade'].min()
variance_grade = df['final_grade'].var()
std_dev_grade = df['final_grade'].std()

print("\nDispersion:")
print("Range:", range_grade)
print("Variance:", variance_grade)
print("Standard Deviation:", std_dev_grade)

# ----------------------------
# 7. PROBABILITY THEORY
# ----------------------------

# Probability that student scores above mean
prob_above_mean = np.mean(df['final_grade'] > mean_grade)

print("\nProbability:")
print("P(Final Grade > Mean):", prob_above_mean)

# ----------------------------
# 8. DISCRETE PROBABILITY DISTRIBUTION (BINOMIAL)
# ----------------------------

# Probability of success = scoring above 60
p = np.mean(df['final_grade'] > 60)
n = 5  # selecting 5 students
k = 3  # exactly 3 students score above 60

binom_prob = stats.binom.pmf(k, n, p)

print("\nBinomial Probability:")
print("P(exactly 3 out of 5 students score above 60):", binom_prob)

# ----------------------------
# 9. NORMAL DISTRIBUTION
# ----------------------------
plt.figure()
x = np.linspace(df['final_grade'].min(), df['final_grade'].max(), 100)
plt.plot(x, stats.norm.pdf(x, mean_grade, std_dev_grade))
plt.title("Normal Distribution Curve: Final Grade")
plt.xlabel("Final Grade")
plt.ylabel("Probability Density")
plt.tight_layout()
plt.savefig(str(output_dir / "normal_distribution.png"))
if os.getenv('SHOW_PLOTS', '0') == '1':
    plt.show()
else:
    plt.close()

# ----------------------------
# 10. CONFIDENCE INTERVAL (95%)
# ----------------------------
confidence_level = 0.95
z = stats.norm.ppf((1 + confidence_level) / 2)
margin_error = z * (std_dev_grade / np.sqrt(sample_size))

ci_lower = mean_grade - margin_error
ci_upper = mean_grade + margin_error

print("\nConfidence Interval (95%):")
print("Lower Bound:", ci_lower)
print("Upper Bound:", ci_upper)

# ----------------------------
# 11. HYPOTHESIS TESTING (ONE-SAMPLE T-TEST)
# ----------------------------

# H0: Mean Final Grade = 50
# H1: Mean Final Grade ≠ 50

t_stat, p_value = stats.ttest_1samp(df['final_grade'], 50)

print("\nHypothesis Testing:")
print("T-Statistic:", t_stat)
# The raw p-value from ttest_1samp may be 0.0 when it's extremely small (underflow).
# We'll compute a more informative representation when that happens.
print("P-Value (raw):", p_value)

# If p_value is zero (underflow), compute log10(p) using the t-distribution survival function
if p_value == 0.0:
    dfree = sample_size - 1
    try:
        # log survival function for one tail; multiply by 2 for two-tailed -> add log(2)
        log_p = np.log(2.0) + stats.t.logsf(abs(t_stat), df=dfree)
    except Exception:
        # fall back to normal approximation if t.logsf not available/underflows
        log_p = np.log(2.0) + stats.norm.logsf(abs(t_stat))

    log10_p = log_p / np.log(10)
    if not np.isfinite(log10_p):
        # too small for floating point; report conservative lower bound using double min
        min_exp = np.floor(np.log10(np.finfo(float).tiny))
        print(f"P-Value: underflowed to 0. Extremely small; p < 10^{min_exp:.0f} (approx double underflow limit)")
    else:
        print(f"P-Value: underflowed to 0. Reported as log10(p) = {log10_p:.2f} (i.e. p ≈ 10^{log10_p:.2f})")
else:
    print("P-Value:", p_value)

# Decision using alpha=0.05
if (p_value == 0.0 and log10_p < np.log10(0.05)) or (p_value != 0.0 and p_value < 0.05):
    print("Reject Null Hypothesis")
else:
    print("Fail to Reject Null Hypothesis")

# Also report effect size (Cohen's d) for practical significance
cohens_d = (mean_grade - 50) / std_dev_grade
print(f"Cohen's d: {cohens_d:.3f} (effect size)")
