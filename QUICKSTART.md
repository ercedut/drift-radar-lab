# Quick Start Guide

## Installation

    pip install -r requirements.txt
    export PYTHONPATH="${PWD}/src"

## Running Examples

### Simulation Mode

Test covariate shift detection:

    python -m cli --mode simulate --scenario covariate_shift --methods ks,psi,mmd,embedding --plot

Test label shift:

    python -m cli --mode simulate --scenario label_shift --methods ks,mmd --plot

Test concept drift:

    python -m cli --mode simulate --scenario concept_drift --methods mmd,embedding --plot

### CSV Mode

Run drift detection on your data:

    python -m cli --mode csv --input yourdata.csv --baseline-size 1000 --window-size 200 --step-size 50 --methods ks,psi,mmd --alpha 0.05 --mtc bh --plot

### Streamlit Dashboard

Launch interactive dashboard:

    streamlit run src/app.py

Then open your browser to the displayed URL (typically http://localhost:8501).

## Output Files

After running, check the reports directory:

- alarms.csv: drift detection results per window
- root_cause.csv: top drifting features for each alarm
- summary.json: overall statistics
- plots/drift_scores.png: time series visualization
- plots/top_features_window_X.png: bar chart of drift magnitude
- plots/distribution_FEATURE_window_X.png: histogram comparisons

## Parameter Tuning

Key parameters to adjust:

- window-size: larger windows improve statistical power but reduce temporal resolution
- step-size: smaller steps provide finer monitoring but increase computation
- alpha: lower values increase sensitivity but raise false alarm rate
- mtc: bonferroni is conservative, bh balances power and control, none maximizes power
- n-calib: more permutations improve threshold accuracy (500 is reasonable default)

## Troubleshooting

If you see import errors, ensure PYTHONPATH is set:

    export PYTHONPATH="${PWD}/src"

If calibration is slow, reduce n-calib or window-size.

If you get too many false alarms, try:
- Increase alpha (e.g., 0.1)
- Use stricter multiple testing correction (bonferroni instead of bh)
- Increase window size for more stable estimates

If you miss drift, try:
- Decrease alpha (e.g., 0.01)
- Use less strict correction (bh or none)
- Decrease window size for faster detection
- Add more methods (multivariate methods like MMD can catch joint shifts)
