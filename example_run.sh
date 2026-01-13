#!/bin/bash
# Author: Emrullah Erce Dutkan
#
# Example runs demonstrating all drift scenarios

export PYTHONPATH="${PWD}/src"

echo "=== Example 1: Covariate Shift with all methods ==="
python -m cli --mode simulate \
    --scenario covariate_shift \
    --methods ks,psi,mmd,embedding \
    --window-size 256 \
    --step-size 64 \
    --baseline-size 1000 \
    --alpha 0.05 \
    --mtc bh \
    --n-calib 500 \
    --plot \
    --output-dir reports/covariate_shift

echo ""
echo "=== Example 2: Label Shift ==="
python -m cli --mode simulate \
    --scenario label_shift \
    --methods ks,mmd \
    --window-size 256 \
    --step-size 64 \
    --baseline-size 1000 \
    --alpha 0.05 \
    --mtc bonferroni \
    --plot \
    --output-dir reports/label_shift

echo ""
echo "=== Example 3: Concept Drift ==="
python -m cli --mode simulate \
    --scenario concept_drift \
    --methods mmd,embedding \
    --window-size 256 \
    --step-size 64 \
    --baseline-size 1000 \
    --alpha 0.05 \
    --plot \
    --output-dir reports/concept_drift

echo ""
echo "All examples completed! Check the reports/ directory for results."
