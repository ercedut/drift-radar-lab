# Author: Emrullah Erce Dutkan

"""
Verification script to test all components of Drift Radar.
"""

import sys
import numpy as np

print("Testing Drift Radar installation...")
print()

# Test imports
print("1. Testing imports...")
try:
    from drift_radar import KSDriftDetector, PSIDriftDetector, MMDDriftDetector, EmbeddingDriftDetector
    from drift_radar.windows import SlidingWindow
    from drift_radar.calibration import PermutationCalibrator, NullSimulationCalibrator
    from drift_radar.mtc import apply_correction
    from drift_radar.root_cause import RootCauseAnalyzer
    from drift_radar.simulate import DriftSimulator
    from drift_radar.preprocess import select_numeric_features, handle_missing
    from drift_radar.io import save_alarms, save_root_cause
    from drift_radar.viz import plot_drift_scores
    print("   ✓ All imports successful")
except ImportError as e:
    print(f"   ✗ Import failed: {e}")
    sys.exit(1)

print()

# Test detectors
print("2. Testing detectors...")
np.random.seed(42)
X_ref = np.random.randn(200, 10)
X_curr = np.random.randn(200, 10) + 0.3

try:
    # KS
    ks = KSDriftDetector(alpha=0.05)
    ks.fit(X_ref)
    score = ks.score(X_curr)
    decision = ks.decide(score)
    assert "alarm" in decision
    print(f"   ✓ KS detector: alarm={decision['alarm']}")

    # PSI
    psi = PSIDriftDetector()
    psi.fit(X_ref)
    score = psi.score(X_curr)
    decision = psi.decide(score)
    assert "alarm" in decision
    print(f"   ✓ PSI detector: alarm={decision['alarm']}")

    # MMD
    mmd = MMDDriftDetector()
    mmd.fit(X_ref)
    score = mmd.score(X_curr)
    decision = mmd.decide(score, threshold=0.01)
    assert "alarm" in decision
    print(f"   ✓ MMD detector: alarm={decision['alarm']}")

    # Embedding
    emb = EmbeddingDriftDetector(n_components=5)
    emb.fit(X_ref)
    score = emb.score(X_curr)
    decision = emb.decide(score, threshold=0.01)
    assert "alarm" in decision
    print(f"   ✓ Embedding detector: alarm={decision['alarm']}")

except Exception as e:
    print(f"   ✗ Detector test failed: {e}")
    sys.exit(1)

print()

# Test sliding window
print("3. Testing sliding window...")
try:
    X_stream = np.random.randn(1000, 10)
    window_iter = SlidingWindow(
        data=X_stream,
        baseline_size=200,
        window_size=100,
        step_size=50,
    )

    count = 0
    for window_idx, ref, curr in window_iter:
        count += 1
        assert ref.shape[1] == 10
        assert curr.shape[1] == 10
        if count >= 3:
            break

    print(f"   ✓ Sliding window: processed {count} windows")

except Exception as e:
    print(f"   ✗ Sliding window test failed: {e}")
    sys.exit(1)

print()

# Test multiple testing correction
print("4. Testing multiple testing correction...")
try:
    pvalues = np.array([0.01, 0.03, 0.05, 0.1, 0.5])

    # Bonferroni
    reject, adjusted = apply_correction(pvalues, alpha=0.05, method="bonferroni")
    assert len(reject) == len(pvalues)
    print(f"   ✓ Bonferroni: {np.sum(reject)} rejections")

    # BH
    reject, qvalues = apply_correction(pvalues, alpha=0.05, method="bh")
    assert len(reject) == len(pvalues)
    print(f"   ✓ Benjamini-Hochberg: {np.sum(reject)} rejections")

except Exception as e:
    print(f"   ✗ Multiple testing correction failed: {e}")
    sys.exit(1)

print()

# Test calibration
print("5. Testing calibration...")
try:
    calibrator = PermutationCalibrator(n_permutations=50, random_state=42)

    X1 = np.random.randn(100, 5)
    X2 = np.random.randn(100, 5)

    def dummy_score(x, y):
        return np.mean((x - y)**2)

    result = calibrator.calibrate(X1, X2, dummy_score, alpha=0.05)
    assert "threshold" in result
    print(f"   ✓ Permutation calibration: threshold={result['threshold']:.4f}")

except Exception as e:
    print(f"   ✗ Calibration test failed: {e}")
    sys.exit(1)

print()

# Test simulation
print("6. Testing simulation scenarios...")
try:
    simulator = DriftSimulator(random_state=42)

    # Covariate shift
    X, y = simulator.covariate_shift_gradual(n_samples=1000, n_features=10)
    assert X.shape == (1000, 10)
    print(f"   ✓ Covariate shift: {X.shape}")

    # Label shift
    X, y = simulator.label_shift(n_samples=1000, n_features=10)
    assert X.shape == (1000, 10)
    print(f"   ✓ Label shift: {X.shape}")

    # Concept drift
    X, y = simulator.concept_drift(n_samples=1000, n_features=10)
    assert X.shape == (1000, 10)
    print(f"   ✓ Concept drift: {X.shape}")

except Exception as e:
    print(f"   ✗ Simulation test failed: {e}")
    sys.exit(1)

print()

# Test root cause
print("7. Testing root cause analysis...")
try:
    feature_names = [f"feature_{i}" for i in range(10)]
    analyzer = RootCauseAnalyzer(feature_names)

    X_ref = np.random.randn(100, 10)
    X_curr = np.random.randn(100, 10) + 0.5

    statistics = np.abs(np.random.randn(10))
    pvalues = np.random.rand(10)
    alarms = pvalues < 0.05

    result = analyzer.analyze_univariate(X_ref, X_curr, statistics, pvalues, alarms, top_k=5)
    assert "top_features" in result
    assert len(result["top_features"]) <= 5
    print(f"   ✓ Root cause analysis: {len(result['top_features'])} top features")

except Exception as e:
    print(f"   ✗ Root cause test failed: {e}")
    sys.exit(1)

print()
print("="*60)
print("All tests passed! Drift Radar is ready to use.")
print("="*60)
print()
print("Next steps:")
print("1. Run CLI: export PYTHONPATH=${PWD}/src && python -m cli --help")
print("2. Run dashboard: streamlit run src/app.py")
print("3. See QUICKSTART.md for more examples")
