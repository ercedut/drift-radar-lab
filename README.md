# Drift Radar

Dataset shift detection and root-cause analysis for streaming data.

## Overview

Drift Radar is a Python toolkit for detecting and diagnosing dataset shift in production machine learning systems. It implements statistical methods for monitoring data distributions over time, alerting when significant drift occurs, and identifying which features are responsible.

The toolkit provides:

- Four drift detection methods with different statistical properties
- Sliding window monitoring for online detection
- Automatic threshold calibration via permutation tests
- Multiple testing correction to control false alarms
- Root-cause analysis identifying top drifting features
- Controlled simulations for validation
- Command-line interface and interactive dashboard

## What is Drift

Dataset shift refers to changes in data distributions over time. Understanding the type of shift is critical for diagnosis.

Data drift (covariate shift): The input distribution p(x) changes, but the relationship between inputs and outputs p(y|x) remains stable. Example: a credit scoring model encounters applicants from a new demographic not seen during training.

Label shift (prior shift): The output distribution p(y) changes, but the input distribution within each class p(x|y) remains similar. Example: in fraud detection, the proportion of fraudulent transactions increases while the characteristics of fraud remain similar.

Concept drift: The relationship between inputs and outputs p(y|x) changes, even if p(x) remains stable. Example: customer preferences shift, so the same product features now predict different purchase behavior.

This toolkit focuses on detecting data drift (covariate shift). While it can also detect symptoms of label shift and concept drift through changes in feature distributions, it does not directly monitor model predictions or performance. For concept drift, monitoring model accuracy alongside data drift provides a more complete picture.

## Methods Implemented

### KS (Kolmogorov-Smirnov)

The two-sample Kolmogorov-Smirnov test is a non-parametric test that measures the maximum distance between the empirical cumulative distribution functions of two samples. It tests the null hypothesis that both samples are drawn from the same continuous distribution.

For each feature independently:
- Compute the KS statistic (maximum vertical distance between ECDFs)
- Compute the p-value under the null hypothesis of no drift
- Reject the null if p-value is below the significance threshold

The p-value indicates the probability of observing a KS statistic this large or larger if the distributions were identical. A small p-value (e.g., less than 0.05) suggests the distributions differ significantly.

Limitations: Tests each feature independently and may miss multivariate drift where individual features do not drift but their joint distribution does.

### PSI (Population Stability Index)

PSI is a heuristic metric commonly used in credit scoring to measure distribution shift. It discretizes a continuous feature into bins and compares the proportion of samples in each bin between reference and current data.

The PSI formula is:

PSI = sum((current_prop - ref_prop) * log(current_prop / ref_prop))

Bins are computed as quantiles on the reference data and held fixed. A smoothing constant (epsilon) is added to avoid division by zero and log(0).

Common thresholds:
- PSI less than 0.1: no significant shift
- PSI between 0.1 and 0.2: moderate shift
- PSI greater than 0.2: significant shift

Limitations: PSI has no formal statistical foundation. The thresholds are arbitrary and not derived from probability theory. Bin choice affects the result. PSI does not provide p-values or statistical significance. Use KS for a principled hypothesis test.

### MMD (Maximum Mean Discrepancy)

MMD measures the distance between the mean embeddings of two distributions in a reproducing kernel Hilbert space. It is a multivariate metric that captures joint distribution changes.

Using an RBF (Gaussian) kernel, MMD computes:

MMD^2(P, Q) = E[k(x, x')] + E[k(y, y')] - 2 E[k(x, y)]

where x ~ P, y ~ Q, and k is the kernel function. An unbiased estimator is used in practice.

The kernel bandwidth (gamma) is set using the median heuristic by default: gamma = 1 / (2 * median^2), where median is the median pairwise distance in the reference sample. This adapts to the scale of the data.

Threshold calibration: Since MMD^2 has no closed-form null distribution for finite samples, we use a permutation test. Pool reference and current samples, shuffle, split, recompute MMD^2, repeat many times. The (1 - alpha) quantile of the null distribution becomes the threshold.

This method can detect multivariate drift that univariate methods miss but does not directly indicate which features are responsible.

### Embedding Drift (PCA)

To reduce dimensionality and improve efficiency for high-dimensional data, this method projects features into a lower-dimensional embedding space via PCA, then applies MMD in that space.

Steps:
1. Fit PCA on reference data
2. Transform reference and current windows into principal component space
3. Compute MMD^2 between transformed distributions
4. Calibrate threshold via permutation test in embedding space

This is not model embedding (which would use hidden layer representations from a trained model). It is a feature space embedding using PCA. The method can detect drift in the directions of highest variance.

The explained variance ratio indicates how much information is retained in the embedding. Per-component mean shifts are reported to aid interpretation.

## Online Detection with Sliding Windows

The toolkit implements streaming monitoring via sliding windows:

- A reference window (baseline) is established from initial data
- A current window slides forward over time with configurable step size
- At each step, drift scores are computed by comparing current to reference
- Alarms are raised when scores exceed calibrated thresholds

Two reference strategies:
- Fixed reference (default): the baseline remains constant, detecting any departure from the initial distribution
- Rolling reference (optional): the baseline is periodically updated using recent data, detecting sudden changes relative to the recent past

Fixed reference is recommended for detecting persistent drift. Rolling reference is useful for adapting to gradual shifts and detecting sudden changes on top of a drifting baseline.

## Multiple Testing Correction

When testing many features independently (KS, and optionally PSI with significance thresholds), the probability of at least one false alarm increases with the number of tests. Multiple testing correction controls the overall error rate.

Two methods are implemented:

Bonferroni correction: Divide the significance level alpha by the number of tests. This controls the family-wise error rate (FWER), the probability of making one or more false discoveries. It is conservative and may reduce power when testing many features.

Benjamini-Hochberg (BH) correction: Controls the false discovery rate (FDR), the expected proportion of false discoveries among all discoveries. It is less conservative than Bonferroni and provides greater power while still controlling error.

The choice of correction depends on the cost of false alarms versus the cost of missed detections. For high-stakes applications where false alarms are costly, Bonferroni is appropriate. For exploratory monitoring where missing drift is more costly, BH is preferable.

## Threshold Calibration

For methods without closed-form p-values (MMD, embedding drift), thresholds are calibrated via simulation under the null hypothesis of no drift.

Permutation test for MMD and embedding drift:
1. Pool reference and current samples
2. Shuffle the pooled data
3. Split into two groups of original sizes
4. Compute the drift statistic
5. Repeat many times (default 500)
6. Use the (1 - alpha) quantile as the threshold

This ensures that under the null hypothesis (no drift), the false alarm rate is approximately alpha.

For univariate methods (KS), p-values are computed directly from the test statistic. Optionally, null simulation can calibrate thresholds for the maximum statistic across features when using multiple testing correction.

The number of permutations (n_calib) controls the precision of the threshold estimate. More permutations improve accuracy but increase computation time.

## Root Cause Analysis

When drift is detected, the toolkit identifies which features contribute most.

For univariate methods (KS, PSI):
- Rank features by drift statistic (KS statistic or PSI value)
- Report top K features with their statistics, p-values, and alarm status
- Compute standardized mean shift: (current_mean - ref_mean) / ref_std
- Compute standardized std shift: (current_std - ref_std) / ref_std

For multivariate methods (MMD, embedding):
- Compute per-feature mean shifts as a post-hoc analysis
- Rank features by absolute standardized mean shift
- Note that these features may not fully explain multivariate drift (joint distribution changes may occur without large marginal shifts)

Visualization outputs:
- Bar chart of top drifting features
- Overlaid histograms comparing reference and current distributions for selected features
- Time series of drift scores with alarm markers

## How to Run

### Installation

Clone the repository and install dependencies:

    git clone <repository-url>
    cd drift-radar-lab
    pip install -r requirements.txt

### Command-Line Interface

Run simulations:

    python -m src.cli --mode simulate --scenario covariate_shift --methods ks,psi,mmd --window-size 256 --step-size 64 --alpha 0.05 --plot

    python -m src.cli --mode simulate --scenario concept_drift --methods mmd,embedding --alpha 0.05 --mtc bh --plot

Run on CSV data:

    python -m src.cli --mode csv --input data.csv --baseline-size 1000 --window-size 200 --step-size 50 --methods ks,psi,mmd,embedding --alpha 0.05 --mtc bh --plot

Arguments:

- mode: simulate or csv
- scenario: covariate_shift, label_shift, concept_drift (for simulate mode)
- input: path to CSV file (for csv mode)
- methods: comma-separated list of methods (ks, psi, mmd, embedding)
- window-size: number of samples per window
- step-size: number of samples to slide forward
- baseline-size: number of samples for reference window
- alpha: significance level (default 0.05)
- mtc: multiple testing correction (bonferroni, bh, none)
- n-calib: number of permutations for threshold calibration (default 500)
- plot: generate plots

### Streamlit Dashboard

Launch the interactive dashboard:

    streamlit run src/app.py

The dashboard provides:
- Mode selection: simulation or CSV upload
- Method selection checkboxes
- Parameter sliders for window sizes and significance level
- Real-time drift score plots with alarm markers
- Root cause analysis for selected alarms
- Interactive distribution comparisons for top features
- Export buttons for alarms and root cause CSV files

## Simulation Scenarios

The toolkit includes three controlled drift scenarios for validation.

### Covariate Shift (Gradual)

A subset of features gradually shifts in mean over a specified range of samples. The shift is linear, increasing from 0 to shift_magnitude standard deviations.

Expected behavior:
- Drift detectors should remain quiet during the stable period
- Alarms should begin appearing as the shift progresses
- KS and PSI will detect affected features individually
- MMD and embedding may detect drift earlier if multiple features shift together

### Covariate Shift (Sudden)

A subset of features abruptly changes mean and variance at a single point in time.

Expected behavior:
- Alarms should appear in the window immediately following the change point
- All methods should detect the shift
- Root cause should identify the shifted features

### Label Shift

The class prior p(y) changes, but the class-conditional distributions p(x|y) remain similar. Samples are drawn from class-specific Gaussians with changing proportions.

Expected behavior:
- Drift detectors may or may not alarm, depending on how much the marginal p(x) changes
- If classes have different feature distributions, the change in class balance will induce marginal shift
- Model performance (accuracy) will degrade if the model was trained on the original prior

### Concept Drift

The decision boundary y = f(x) changes. The simulation rotates the classification boundary in feature space.

Expected behavior:
- Drift detectors may not alarm if the marginal p(x) remains stable
- Model performance will degrade because the relationship between features and labels has changed
- This demonstrates the difference between data drift and concept drift

To observe performance degradation, the simulation includes an optional model evaluation function that trains a logistic regression classifier on the baseline and tracks accuracy over time.

## What to Expect from Simulations

Run all three scenarios and compare results:

    python -m src.cli --mode simulate --scenario covariate_shift --methods ks,psi,mmd,embedding --alpha 0.05 --mtc bh --plot

    python -m src.cli --mode simulate --scenario label_shift --methods ks,psi,mmd,embedding --alpha 0.05 --mtc bh --plot

    python -m src.cli --mode simulate --scenario concept_drift --methods ks,psi,mmd,embedding --alpha 0.05 --mtc bh --plot

Covariate shift: All methods should detect drift. KS and PSI will identify the shifted features. MMD and embedding will raise alarms but require post-hoc analysis for feature-level interpretation.

Label shift: If class distributions differ, drift detection will alarm when the prior changes. The magnitude depends on class separation. Model performance degrades.

Concept drift: Data drift may not be detected if p(x) is stable, but model performance degrades. This highlights the need to monitor both data distributions and model accuracy.

Adjust parameters to explore trade-offs:
- Lower alpha increases sensitivity but raises false alarm rate
- Larger window sizes improve statistical power but reduce temporal resolution
- Smaller step sizes provide finer-grained monitoring but increase computation
- Multiple testing correction (Bonferroni vs BH vs none) affects alarm rates

## Outputs

The CLI generates the following outputs in the reports directory:

- alarms.csv: one row per (window, method) with score, threshold, and alarm status
- root_cause.csv: one row per (alarm, feature) with drift metrics
- summary.json: overall statistics including number of alarms per method
- plots/drift_scores.png: time series of drift scores with alarm markers
- plots/top_features_window_X.png: bar chart of top features for alarm at window X
- plots/distribution_FEATURE_window_X.png: histogram comparison for a feature
- plots/model_performance.png: accuracy over time (for label_shift and concept_drift)

## Limitations and Honest Guidance

This is a research and educational toolkit. The methods implemented are based on established statistical tests, but applying them to production systems requires careful consideration:

- Threshold calibration assumes the reference window is representative of the null distribution. If the reference is already drifted, thresholds may be miscalibrated.
- Permutation tests require sufficient sample size for accurate threshold estimates. Small windows or few permutations reduce reliability.
- PSI thresholds (0.1, 0.2) are industry heuristics with no formal justification. They may not generalize to all domains.
- Multivariate drift detection (MMD, embedding) can detect joint distribution changes but does not automatically identify root causes. Per-feature analysis is provided as a diagnostic aid but may not fully explain multivariate drift.
- Multiple testing correction controls the overall error rate but reduces per-test power. The choice of correction depends on your tolerance for false alarms versus missed detections.
- Concept drift (changes in p(y|x)) may not be detected by these methods if p(x) remains stable. Always monitor model performance alongside data drift.
- High-dimensional data with weak drift in many features may be difficult to detect with limited sample sizes. Consider dimensionality reduction or focusing on a subset of critical features.

For production use, validate the methods on your data and establish baselines during a stable period. Combine statistical monitoring with domain knowledge and model performance tracking.

No claims are made about detection latency, scalability to millions of features, or optimality under specific loss functions. The methods are general-purpose and may require tuning for your application.

## License

This project is provided as-is for educational and research purposes.

## Author

Emrullah Erce Dutkan
