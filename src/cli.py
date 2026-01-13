# Author: Emrullah Erce Dutkan

"""
Command-line interface for Drift Radar.
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from drift_radar.config import DEFAULT_CONFIG, DETECTOR_NAMES, DRIFT_SCENARIOS
from drift_radar.windows import SlidingWindow
from drift_radar.detectors.ks import KSDriftDetector
from drift_radar.detectors.psi import PSIDriftDetector
from drift_radar.detectors.mmd import MMDDriftDetector
from drift_radar.detectors.embedding import EmbeddingDriftDetector
from drift_radar.calibration import PermutationCalibrator, NullSimulationCalibrator
from drift_radar.mtc import apply_correction
from drift_radar.root_cause import RootCauseAnalyzer
from drift_radar.simulate import DriftSimulator, evaluate_model_performance
from drift_radar.preprocess import select_numeric_features, handle_missing
from drift_radar.io import load_csv_data, save_alarms, save_root_cause, save_summary
from drift_radar.viz import (
    plot_drift_scores,
    plot_top_drift_features,
    plot_feature_distributions,
    plot_model_performance,
)


def run_simulation(args):
    """Run drift detection on simulated data."""
    print(f"Running simulation: {args.scenario}")
    print(f"Methods: {args.methods}")
    print(f"Window size: {args.window_size}, Step size: {args.step_size}")
    print(f"Alpha: {args.alpha}, MTC: {args.mtc}")
    print()

    # Generate simulated data
    simulator = DriftSimulator(random_state=args.random_state)
    X, y = simulator.get_scenario(
        args.scenario, n_samples=args.n_samples, n_features=args.n_features
    )

    # Handle missing values
    X = handle_missing(X)

    feature_names = [f"feature_{i}" for i in range(X.shape[1])]

    # Initialize sliding window
    window_iter = SlidingWindow(
        data=X,
        baseline_size=args.baseline_size,
        window_size=args.window_size,
        step_size=args.step_size,
    )

    reference = window_iter.reference

    # Initialize detectors
    detectors = {}
    if "ks" in args.methods:
        detectors["ks"] = KSDriftDetector(alpha=args.alpha, feature_names=feature_names)
        detectors["ks"].fit(reference)

    if "psi" in args.methods:
        detectors["psi"] = PSIDriftDetector(
            n_bins=args.psi_bins, threshold=0.1, feature_names=feature_names
        )
        detectors["psi"].fit(reference)

    if "mmd" in args.methods:
        detectors["mmd"] = MMDDriftDetector(random_state=args.random_state)
        detectors["mmd"].fit(reference)

    if "embedding" in args.methods:
        detectors["embedding"] = EmbeddingDriftDetector(
            n_components=args.embedding_n_components, random_state=args.random_state
        )
        detectors["embedding"].fit(reference)

    # Calibrate thresholds
    print("Calibrating thresholds...")
    thresholds = {}

    if "mmd" in args.methods:
        calibrator = PermutationCalibrator(
            n_permutations=args.n_calib, random_state=args.random_state
        )
        # Use first window for calibration
        first_current = X[args.baseline_size : args.baseline_size + args.window_size]
        calib_result = calibrator.calibrate(
            reference,
            first_current,
            lambda x, y: detectors["mmd"]._compute_mmd2(x, y),
            alpha=args.alpha,
        )
        thresholds["mmd"] = calib_result["threshold"]
        print(f"MMD threshold: {thresholds['mmd']:.6f}")

    if "embedding" in args.methods:
        calibrator = PermutationCalibrator(
            n_permutations=args.n_calib, random_state=args.random_state
        )
        first_current = X[args.baseline_size : args.baseline_size + args.window_size]
        ref_emb = detectors["embedding"].reference_embedded
        curr_emb = detectors["embedding"].pca.transform(first_current)
        calib_result = calibrator.calibrate(
            ref_emb,
            curr_emb,
            lambda x, y: detectors["embedding"]._compute_mmd2(x, y),
            alpha=args.alpha,
        )
        thresholds["embedding"] = calib_result["threshold"]
        print(f"Embedding threshold: {thresholds['embedding']:.6f}")

    print()

    # Run drift detection
    print("Running drift detection...")
    window_indices = []
    scores = {method: [] for method in detectors.keys()}
    alarms = {method: [] for method in detectors.keys()}
    all_alarm_records = []
    all_root_causes = []

    root_cause_analyzer = RootCauseAnalyzer(feature_names)

    for window_idx, ref, curr in window_iter:
        window_indices.append(window_idx)

        for method, detector in detectors.items():
            score_result = detector.score(curr)

            if method == "ks":
                score_val = score_result["max_statistic"]
                scores[method].append(score_val)

                # Apply multiple testing correction
                reject, adjusted = apply_correction(
                    score_result["pvalues"], args.alpha, args.mtc
                )

                decision = detector.decide(score_result, adjusted_alpha=adjusted)
                alarm = decision["alarm"]
                alarms[method].append(alarm)

                # Record alarm
                all_alarm_records.append(
                    {
                        "window_idx": window_idx,
                        "method": method,
                        "score": score_val,
                        "threshold": args.alpha,
                        "alarm": alarm,
                    }
                )

                # Root cause if alarm
                if alarm:
                    rc = root_cause_analyzer.analyze_univariate(
                        ref,
                        curr,
                        score_result["statistics"],
                        score_result["pvalues"],
                        decision["per_feature_alarm"],
                        top_k=10,
                    )
                    rc["window_idx"] = window_idx
                    rc["method"] = method
                    all_root_causes.append(rc)

            elif method == "psi":
                score_val = score_result["max_psi"]
                scores[method].append(score_val)

                decision = detector.decide(score_result)
                alarm = decision["alarm"]
                alarms[method].append(alarm)

                all_alarm_records.append(
                    {
                        "window_idx": window_idx,
                        "method": method,
                        "score": score_val,
                        "threshold": detector.threshold,
                        "alarm": alarm,
                    }
                )

                if alarm:
                    rc = root_cause_analyzer.analyze_univariate(
                        ref,
                        curr,
                        score_result["psi_scores"],
                        None,
                        decision["per_feature_alarm"],
                        top_k=10,
                    )
                    rc["window_idx"] = window_idx
                    rc["method"] = method
                    all_root_causes.append(rc)

            elif method in ["mmd", "embedding"]:
                score_val = score_result["mmd2"]
                scores[method].append(score_val)

                decision = detector.decide(score_result, thresholds[method])
                alarm = decision["alarm"]
                alarms[method].append(alarm)

                all_alarm_records.append(
                    {
                        "window_idx": window_idx,
                        "method": method,
                        "score": score_val,
                        "threshold": thresholds[method],
                        "alarm": alarm,
                    }
                )

                if alarm:
                    rc = root_cause_analyzer.analyze_multivariate(ref, curr, top_k=10)
                    rc["window_idx"] = window_idx
                    rc["method"] = method
                    all_root_causes.append(rc)

    print(f"Processed {len(window_indices)} windows")
    print()

    # Print summary
    for method in detectors.keys():
        n_alarms = sum(alarms[method])
        print(f"{method.upper()}: {n_alarms} alarms out of {len(window_indices)} windows")

    print()

    # Print first few alarms with root cause
    if all_root_causes:
        print("Root cause for first alarm:")
        rc = all_root_causes[0]
        print(f"Window {rc['window_idx']}, Method: {rc['method']}")
        print("Top 5 features:")
        for feat in rc["top_features"][:5]:
            print(f"  {feat['feature_name']}: ", end="")
            if "statistic" in feat:
                print(f"statistic={feat['statistic']:.4f}, pvalue={feat.get('pvalue', 'N/A')}, ", end="")
            print(f"mean_shift={feat.get('mean_shift', 'N/A'):.4f}")
        print()

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_alarms(all_alarm_records, output_dir / "alarms.csv")
    print(f"Saved alarms to {output_dir / 'alarms.csv'}")

    if all_root_causes:
        save_root_cause(all_root_causes, output_dir / "root_cause.csv")
        print(f"Saved root cause to {output_dir / 'root_cause.csv'}")

    summary = {
        "scenario": args.scenario,
        "n_samples": args.n_samples,
        "n_features": args.n_features,
        "window_size": args.window_size,
        "step_size": args.step_size,
        "baseline_size": args.baseline_size,
        "alpha": args.alpha,
        "mtc": args.mtc,
        "methods": list(detectors.keys()),
        "n_windows": len(window_indices),
        "n_alarms": {method: int(sum(alarms[method])) for method in detectors.keys()},
    }
    save_summary(summary, output_dir / "summary.json")
    print(f"Saved summary to {output_dir / 'summary.json'}")
    print()

    # Generate plots if requested
    if args.plot:
        print("Generating plots...")
        plot_dir = output_dir / "plots"
        plot_dir.mkdir(exist_ok=True)

        # Drift scores plot
        plot_drift_scores(
            window_indices,
            scores,
            alarms,
            thresholds,
            plot_dir / "drift_scores.png",
            title=f"Drift Scores: {args.scenario}",
        )
        print(f"Saved drift scores plot to {plot_dir / 'drift_scores.png'}")

        # Top features plot for first alarm
        if all_root_causes:
            rc = all_root_causes[0]
            metric = "statistic" if "statistic" in rc["top_features"][0] else "mean_shift"
            plot_top_drift_features(
                rc["top_features"],
                plot_dir / f"top_features_window_{rc['window_idx']}.png",
                metric=metric,
                title=f"Top Drift Features (Window {rc['window_idx']}, {rc['method']})",
            )
            window_id = rc['window_idx']
            print(f"Saved top features plot to {plot_dir / f'top_features_window_{window_id}.png'}")

            # Distribution plots for top 3 features
            for i, feat in enumerate(rc["top_features"][:3]):
                feat_idx = feat["feature_idx"]
                feat_name = feat["feature_name"]
                window_ref = reference
                window_curr = X[
                    args.baseline_size
                    + rc["window_idx"] * args.step_size : args.baseline_size
                    + rc["window_idx"] * args.step_size
                    + args.window_size
                ]
                plot_feature_distributions(
                    window_ref,
                    window_curr,
                    feat_idx,
                    feat_name,
                    plot_dir / f"distribution_{feat_name}_window_{rc['window_idx']}.png",
                )
            print(f"Saved distribution plots for top 3 features")

        # Model performance if labels available
        if y is not None and args.scenario in ["label_shift", "concept_drift"]:
            window_idx_arr, accuracies = evaluate_model_performance(
                X, y, args.window_size, args.step_size, args.baseline_size
            )
            plot_model_performance(
                window_idx_arr,
                accuracies,
                alarms,
                window_indices,
                plot_dir / "model_performance.png",
            )
            print(f"Saved model performance plot to {plot_dir / 'model_performance.png'}")

        print()

    print("Done!")


def run_csv(args):
    """Run drift detection on CSV data."""
    print(f"Running drift detection on CSV: {args.input}")
    print(f"Methods: {args.methods}")
    print(f"Window size: {args.window_size}, Step size: {args.step_size}")
    print(f"Alpha: {args.alpha}, MTC: {args.mtc}")
    print()

    # Load data
    df = load_csv_data(args.input, time_col=args.time_col)

    # Select features
    if args.features:
        feature_cols = args.features.split(",")
        X = df[feature_cols].values
        feature_names = feature_cols
    else:
        exclude = [args.time_col] if args.time_col else []
        df_numeric = select_numeric_features(df, exclude_cols=exclude)
        X = df_numeric.values
        feature_names = df_numeric.columns.tolist()

    print(f"Loaded {len(X)} samples with {X.shape[1]} features")
    print(f"Features: {feature_names[:5]}{'...' if len(feature_names) > 5 else ''}")
    print()

    # Handle missing values
    X = handle_missing(X)

    # Initialize sliding window
    window_iter = SlidingWindow(
        data=X,
        baseline_size=args.baseline_size,
        window_size=args.window_size,
        step_size=args.step_size,
    )

    reference = window_iter.reference

    # Initialize detectors
    detectors = {}
    if "ks" in args.methods:
        detectors["ks"] = KSDriftDetector(alpha=args.alpha, feature_names=feature_names)
        detectors["ks"].fit(reference)

    if "psi" in args.methods:
        detectors["psi"] = PSIDriftDetector(
            n_bins=args.psi_bins, threshold=0.1, feature_names=feature_names
        )
        detectors["psi"].fit(reference)

    if "mmd" in args.methods:
        detectors["mmd"] = MMDDriftDetector(random_state=args.random_state)
        detectors["mmd"].fit(reference)

    if "embedding" in args.methods:
        detectors["embedding"] = EmbeddingDriftDetector(
            n_components=min(args.embedding_n_components, X.shape[1]),
            random_state=args.random_state,
        )
        detectors["embedding"].fit(reference)

    # Calibrate thresholds
    print("Calibrating thresholds...")
    thresholds = {}

    if "mmd" in args.methods:
        calibrator = PermutationCalibrator(
            n_permutations=args.n_calib, random_state=args.random_state
        )
        first_current = X[args.baseline_size : args.baseline_size + args.window_size]
        calib_result = calibrator.calibrate(
            reference,
            first_current,
            lambda x, y: detectors["mmd"]._compute_mmd2(x, y),
            alpha=args.alpha,
        )
        thresholds["mmd"] = calib_result["threshold"]
        print(f"MMD threshold: {thresholds['mmd']:.6f}")

    if "embedding" in args.methods:
        calibrator = PermutationCalibrator(
            n_permutations=args.n_calib, random_state=args.random_state
        )
        first_current = X[args.baseline_size : args.baseline_size + args.window_size]
        ref_emb = detectors["embedding"].reference_embedded
        curr_emb = detectors["embedding"].pca.transform(first_current)
        calib_result = calibrator.calibrate(
            ref_emb,
            curr_emb,
            lambda x, y: detectors["embedding"]._compute_mmd2(x, y),
            alpha=args.alpha,
        )
        thresholds["embedding"] = calib_result["threshold"]
        print(f"Embedding threshold: {thresholds['embedding']:.6f}")

    print()

    # Run drift detection
    print("Running drift detection...")
    window_indices = []
    scores = {method: [] for method in detectors.keys()}
    alarms = {method: [] for method in detectors.keys()}
    all_alarm_records = []
    all_root_causes = []

    root_cause_analyzer = RootCauseAnalyzer(feature_names)

    for window_idx, ref, curr in window_iter:
        window_indices.append(window_idx)

        for method, detector in detectors.items():
            score_result = detector.score(curr)

            if method == "ks":
                score_val = score_result["max_statistic"]
                scores[method].append(score_val)

                reject, adjusted = apply_correction(
                    score_result["pvalues"], args.alpha, args.mtc
                )

                decision = detector.decide(score_result, adjusted_alpha=adjusted)
                alarm = decision["alarm"]
                alarms[method].append(alarm)

                all_alarm_records.append(
                    {
                        "window_idx": window_idx,
                        "method": method,
                        "score": score_val,
                        "threshold": args.alpha,
                        "alarm": alarm,
                    }
                )

                if alarm:
                    rc = root_cause_analyzer.analyze_univariate(
                        ref,
                        curr,
                        score_result["statistics"],
                        score_result["pvalues"],
                        decision["per_feature_alarm"],
                        top_k=10,
                    )
                    rc["window_idx"] = window_idx
                    rc["method"] = method
                    all_root_causes.append(rc)

            elif method == "psi":
                score_val = score_result["max_psi"]
                scores[method].append(score_val)

                decision = detector.decide(score_result)
                alarm = decision["alarm"]
                alarms[method].append(alarm)

                all_alarm_records.append(
                    {
                        "window_idx": window_idx,
                        "method": method,
                        "score": score_val,
                        "threshold": detector.threshold,
                        "alarm": alarm,
                    }
                )

                if alarm:
                    rc = root_cause_analyzer.analyze_univariate(
                        ref,
                        curr,
                        score_result["psi_scores"],
                        None,
                        decision["per_feature_alarm"],
                        top_k=10,
                    )
                    rc["window_idx"] = window_idx
                    rc["method"] = method
                    all_root_causes.append(rc)

            elif method in ["mmd", "embedding"]:
                score_val = score_result["mmd2"]
                scores[method].append(score_val)

                decision = detector.decide(score_result, thresholds[method])
                alarm = decision["alarm"]
                alarms[method].append(alarm)

                all_alarm_records.append(
                    {
                        "window_idx": window_idx,
                        "method": method,
                        "score": score_val,
                        "threshold": thresholds[method],
                        "alarm": alarm,
                    }
                )

                if alarm:
                    rc = root_cause_analyzer.analyze_multivariate(ref, curr, top_k=10)
                    rc["window_idx"] = window_idx
                    rc["method"] = method
                    all_root_causes.append(rc)

    print(f"Processed {len(window_indices)} windows")
    print()

    # Print summary
    for method in detectors.keys():
        n_alarms = sum(alarms[method])
        print(f"{method.upper()}: {n_alarms} alarms out of {len(window_indices)} windows")

    print()

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_alarms(all_alarm_records, output_dir / "alarms.csv")
    print(f"Saved alarms to {output_dir / 'alarms.csv'}")

    if all_root_causes:
        save_root_cause(all_root_causes, output_dir / "root_cause.csv")
        print(f"Saved root cause to {output_dir / 'root_cause.csv'}")

    # Generate plots if requested
    if args.plot:
        print("Generating plots...")
        plot_dir = output_dir / "plots"
        plot_dir.mkdir(exist_ok=True)

        plot_drift_scores(
            window_indices,
            scores,
            alarms,
            thresholds,
            plot_dir / "drift_scores.png",
        )
        print(f"Saved drift scores plot to {plot_dir / 'drift_scores.png'}")

    print("Done!")


def main():
    parser = argparse.ArgumentParser(
        description="Drift Radar: Dataset shift detection and root-cause analysis"
    )

    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["simulate", "csv"],
        help="Run mode: simulate or csv",
    )

    # Simulation-specific arguments
    parser.add_argument(
        "--scenario",
        type=str,
        choices=DRIFT_SCENARIOS,
        help="Drift scenario for simulation mode",
    )
    parser.add_argument(
        "--n-samples", type=int, default=5000, help="Number of samples for simulation"
    )
    parser.add_argument(
        "--n-features", type=int, default=20, help="Number of features for simulation"
    )

    # CSV-specific arguments
    parser.add_argument("--input", type=str, help="Path to input CSV file")
    parser.add_argument("--time-col", type=str, help="Name of time column")
    parser.add_argument(
        "--features", type=str, help="Comma-separated list of feature columns"
    )

    # Common arguments
    parser.add_argument(
        "--methods",
        type=str,
        default="ks,psi,mmd,embedding",
        help="Comma-separated list of methods",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=DEFAULT_CONFIG["window_size"],
        help="Window size",
    )
    parser.add_argument(
        "--step-size",
        type=int,
        default=DEFAULT_CONFIG["step_size"],
        help="Step size",
    )
    parser.add_argument(
        "--baseline-size",
        type=int,
        default=DEFAULT_CONFIG["baseline_size"],
        help="Baseline size",
    )
    parser.add_argument(
        "--alpha", type=float, default=DEFAULT_CONFIG["alpha"], help="Significance level"
    )
    parser.add_argument(
        "--mtc",
        type=str,
        default=DEFAULT_CONFIG["mtc"],
        choices=["bonferroni", "bh", "none"],
        help="Multiple testing correction method",
    )
    parser.add_argument(
        "--n-calib",
        type=int,
        default=DEFAULT_CONFIG["n_calib"],
        help="Number of calibration permutations",
    )
    parser.add_argument(
        "--psi-bins",
        type=int,
        default=DEFAULT_CONFIG["psi_bins"],
        help="Number of bins for PSI",
    )
    parser.add_argument(
        "--embedding-n-components",
        type=int,
        default=DEFAULT_CONFIG["embedding_n_components"],
        help="Number of PCA components for embedding drift",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_CONFIG["random_state"],
        help="Random seed",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_CONFIG["output_dir"],
        help="Output directory",
    )
    parser.add_argument("--plot", action="store_true", help="Generate plots")

    args = parser.parse_args()

    # Parse methods
    args.methods = [m.strip() for m in args.methods.split(",")]
    for method in args.methods:
        if method not in DETECTOR_NAMES:
            print(f"Error: Unknown method '{method}'")
            print(f"Available methods: {', '.join(DETECTOR_NAMES)}")
            sys.exit(1)

    # Validate mode-specific arguments
    if args.mode == "simulate":
        if args.scenario is None:
            print("Error: --scenario is required for simulate mode")
            sys.exit(1)
        run_simulation(args)
    elif args.mode == "csv":
        if args.input is None:
            print("Error: --input is required for csv mode")
            sys.exit(1)
        run_csv(args)


if __name__ == "__main__":
    main()
