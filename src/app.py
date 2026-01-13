# Author: Emrullah Erce Dutkan

"""
Streamlit dashboard for Drift Radar.
"""

import streamlit as st
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

from drift_radar.windows import SlidingWindow
from drift_radar.detectors.ks import KSDriftDetector
from drift_radar.detectors.psi import PSIDriftDetector
from drift_radar.detectors.mmd import MMDDriftDetector
from drift_radar.detectors.embedding import EmbeddingDriftDetector
from drift_radar.calibration import PermutationCalibrator
from drift_radar.mtc import apply_correction
from drift_radar.root_cause import RootCauseAnalyzer
from drift_radar.simulate import DriftSimulator, evaluate_model_performance
from drift_radar.preprocess import select_numeric_features, handle_missing
from drift_radar.io import load_csv_data, save_alarms, save_root_cause
from drift_radar.viz import (
    plot_drift_scores,
    plot_top_drift_features,
    plot_feature_distributions,
    plot_model_performance,
)

st.set_page_config(page_title="Drift Radar", layout="wide")


def main():
    st.title("Drift Radar: Dataset Shift Detection")

    st.sidebar.header("Configuration")

    # Mode selection
    mode = st.sidebar.radio("Mode", ["Simulation", "Upload CSV"])

    # Method selection
    st.sidebar.subheader("Detection Methods")
    use_ks = st.sidebar.checkbox("KS (Kolmogorov-Smirnov)", value=True)
    use_psi = st.sidebar.checkbox("PSI (Population Stability Index)", value=True)
    use_mmd = st.sidebar.checkbox("MMD (Maximum Mean Discrepancy)", value=True)
    use_embedding = st.sidebar.checkbox("Embedding Drift (PCA)", value=True)

    # Parameters
    st.sidebar.subheader("Parameters")
    window_size = st.sidebar.number_input("Window Size", min_value=50, value=256, step=50)
    step_size = st.sidebar.number_input("Step Size", min_value=10, value=64, step=10)
    baseline_size = st.sidebar.number_input(
        "Baseline Size", min_value=100, value=1000, step=100
    )
    alpha = st.sidebar.slider("Alpha (Significance)", 0.01, 0.1, 0.05, 0.01)
    mtc = st.sidebar.selectbox(
        "Multiple Testing Correction", ["bonferroni", "bh", "none"]
    )
    n_calib = st.sidebar.number_input(
        "Calibration Permutations", min_value=100, value=500, step=100
    )

    if mode == "Simulation":
        run_simulation_mode(
            use_ks,
            use_psi,
            use_mmd,
            use_embedding,
            window_size,
            step_size,
            baseline_size,
            alpha,
            mtc,
            n_calib,
        )
    else:
        run_csv_mode(
            use_ks,
            use_psi,
            use_mmd,
            use_embedding,
            window_size,
            step_size,
            baseline_size,
            alpha,
            mtc,
            n_calib,
        )


def run_simulation_mode(
    use_ks, use_psi, use_mmd, use_embedding, window_size, step_size, baseline_size, alpha, mtc, n_calib
):
    st.header("Simulation Mode")

    col1, col2 = st.columns(2)

    with col1:
        scenario = st.selectbox(
            "Drift Scenario",
            ["covariate_shift", "label_shift", "concept_drift"],
        )

    with col2:
        n_samples = st.number_input("Number of Samples", min_value=1000, value=5000, step=500)

    n_features = st.number_input("Number of Features", min_value=5, value=20, step=5)

    if st.button("Run Detection"):
        with st.spinner("Generating simulated data..."):
            simulator = DriftSimulator(random_state=42)
            X, y = simulator.get_scenario(scenario, n_samples=n_samples, n_features=n_features)
            X = handle_missing(X)

        feature_names = [f"feature_{i}" for i in range(X.shape[1])]

        with st.spinner("Running drift detection..."):
            results = run_drift_detection(
                X,
                feature_names,
                use_ks,
                use_psi,
                use_mmd,
                use_embedding,
                window_size,
                step_size,
                baseline_size,
                alpha,
                mtc,
                n_calib,
            )

        display_results(results, X, y, scenario, baseline_size, window_size, step_size)


def run_csv_mode(
    use_ks, use_psi, use_mmd, use_embedding, window_size, step_size, baseline_size, alpha, mtc, n_calib
):
    st.header("CSV Upload Mode")

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        st.subheader("Data Preview")
        st.dataframe(df.head())

        time_col = st.selectbox(
            "Time Column (optional)", ["None"] + df.columns.tolist(), index=0
        )
        time_col = None if time_col == "None" else time_col

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = st.multiselect(
            "Select Features", numeric_cols, default=numeric_cols[:5]
        )

        if st.button("Run Detection"):
            if not feature_cols:
                st.error("Please select at least one feature")
                return

            X = df[feature_cols].values
            X = handle_missing(X)

            st.info(f"Using {len(X)} samples with {len(feature_cols)} features")

            with st.spinner("Running drift detection..."):
                results = run_drift_detection(
                    X,
                    feature_cols,
                    use_ks,
                    use_psi,
                    use_mmd,
                    use_embedding,
                    window_size,
                    step_size,
                    baseline_size,
                    alpha,
                    mtc,
                    n_calib,
                )

            display_results(results, X, None, "csv_data", baseline_size, window_size, step_size)


def run_drift_detection(
    X,
    feature_names,
    use_ks,
    use_psi,
    use_mmd,
    use_embedding,
    window_size,
    step_size,
    baseline_size,
    alpha,
    mtc,
    n_calib,
):
    """Run drift detection and return results."""
    window_iter = SlidingWindow(
        data=X,
        baseline_size=baseline_size,
        window_size=window_size,
        step_size=step_size,
    )

    reference = window_iter.reference

    # Initialize detectors
    detectors = {}
    if use_ks:
        detectors["ks"] = KSDriftDetector(alpha=alpha, feature_names=feature_names)
        detectors["ks"].fit(reference)

    if use_psi:
        detectors["psi"] = PSIDriftDetector(n_bins=10, threshold=0.1, feature_names=feature_names)
        detectors["psi"].fit(reference)

    if use_mmd:
        detectors["mmd"] = MMDDriftDetector(random_state=42)
        detectors["mmd"].fit(reference)

    if use_embedding:
        n_components = min(10, X.shape[1])
        detectors["embedding"] = EmbeddingDriftDetector(n_components=n_components, random_state=42)
        detectors["embedding"].fit(reference)

    # Calibrate thresholds
    thresholds = {}

    if use_mmd:
        calibrator = PermutationCalibrator(n_permutations=n_calib, random_state=42)
        first_current = X[baseline_size : baseline_size + window_size]
        calib_result = calibrator.calibrate(
            reference,
            first_current,
            lambda x, y: detectors["mmd"]._compute_mmd2(x, y),
            alpha=alpha,
        )
        thresholds["mmd"] = calib_result["threshold"]

    if use_embedding:
        calibrator = PermutationCalibrator(n_permutations=n_calib, random_state=42)
        first_current = X[baseline_size : baseline_size + window_size]
        ref_emb = detectors["embedding"].reference_embedded
        curr_emb = detectors["embedding"].pca.transform(first_current)
        calib_result = calibrator.calibrate(
            ref_emb,
            curr_emb,
            lambda x, y: detectors["embedding"]._compute_mmd2(x, y),
            alpha=alpha,
        )
        thresholds["embedding"] = calib_result["threshold"]

    # Run detection
    window_indices = []
    scores = {method: [] for method in detectors.keys()}
    alarms = {method: [] for method in detectors.keys()}
    all_root_causes = []

    root_cause_analyzer = RootCauseAnalyzer(feature_names)

    for window_idx, ref, curr in window_iter:
        window_indices.append(window_idx)

        for method, detector in detectors.items():
            score_result = detector.score(curr)

            if method == "ks":
                score_val = score_result["max_statistic"]
                scores[method].append(score_val)

                reject, adjusted = apply_correction(score_result["pvalues"], alpha, mtc)
                decision = detector.decide(score_result, adjusted_alpha=adjusted)
                alarm = decision["alarm"]
                alarms[method].append(alarm)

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
                    rc["reference"] = ref
                    rc["current"] = curr
                    all_root_causes.append(rc)

            elif method == "psi":
                score_val = score_result["max_psi"]
                scores[method].append(score_val)

                decision = detector.decide(score_result)
                alarm = decision["alarm"]
                alarms[method].append(alarm)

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
                    rc["reference"] = ref
                    rc["current"] = curr
                    all_root_causes.append(rc)

            elif method in ["mmd", "embedding"]:
                score_val = score_result["mmd2"]
                scores[method].append(score_val)

                decision = detector.decide(score_result, thresholds[method])
                alarm = decision["alarm"]
                alarms[method].append(alarm)

                if alarm:
                    rc = root_cause_analyzer.analyze_multivariate(ref, curr, top_k=10)
                    rc["window_idx"] = window_idx
                    rc["method"] = method
                    rc["reference"] = ref
                    rc["current"] = curr
                    all_root_causes.append(rc)

    return {
        "window_indices": window_indices,
        "scores": scores,
        "alarms": alarms,
        "thresholds": thresholds,
        "root_causes": all_root_causes,
        "reference": reference,
    }


def display_results(results, X, y, scenario, baseline_size, window_size, step_size):
    """Display detection results."""
    st.subheader("Detection Results")

    # Summary metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Windows", len(results["window_indices"]))

    with col2:
        total_alarms = sum(sum(alarms) for alarms in results["alarms"].values())
        st.metric("Total Alarms", total_alarms)

    with col3:
        alarm_rate = (
            total_alarms / (len(results["window_indices"]) * len(results["alarms"]))
            if results["alarms"]
            else 0
        )
        st.metric("Alarm Rate", f"{alarm_rate:.2%}")

    # Per-method summary
    st.subheader("Alarms per Method")
    summary_data = []
    for method, alarm_list in results["alarms"].items():
        n_alarms = sum(alarm_list)
        summary_data.append({"Method": method.upper(), "Alarms": n_alarms})

    st.table(pd.DataFrame(summary_data))

    # Drift scores plot
    st.subheader("Drift Scores Over Time")

    fig, axes = plt.subplots(
        len(results["scores"]), 1, figsize=(12, 3 * len(results["scores"])), sharex=True
    )

    if len(results["scores"]) == 1:
        axes = [axes]

    for ax, (method, score_list) in zip(axes, results["scores"].items()):
        ax.plot(results["window_indices"], score_list, label=f"{method} score", linewidth=2)

        if method in results["thresholds"]:
            ax.axhline(
                results["thresholds"][method],
                color="red",
                linestyle="--",
                label=f"threshold",
            )

        if method in results["alarms"]:
            alarm_idx = [
                results["window_indices"][i] for i, a in enumerate(results["alarms"][method]) if a
            ]
            alarm_scores = [score_list[i] for i, a in enumerate(results["alarms"][method]) if a]
            if alarm_idx:
                ax.scatter(alarm_idx, alarm_scores, color="red", s=100, marker="x", zorder=5)

        ax.set_ylabel(f"{method} score")
        ax.legend()
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Window Index")

    st.pyplot(fig)
    plt.close()

    # Root cause analysis
    if results["root_causes"]:
        st.subheader("Root Cause Analysis")

        alarm_selection = st.selectbox(
            "Select Alarm",
            [f"Window {rc['window_idx']} ({rc['method']})" for rc in results["root_causes"]],
        )

        selected_idx = int(alarm_selection.split()[1])
        selected_rc = [rc for rc in results["root_causes"] if rc["window_idx"] == selected_idx][0]

        st.write(f"Method: {selected_rc['method'].upper()}")
        st.write(f"Window Index: {selected_rc['window_idx']}")

        # Top features table
        st.write("Top Drifting Features:")
        top_features_df = pd.DataFrame(selected_rc["top_features"][:10])
        st.dataframe(top_features_df)

        # Top features bar chart
        feature_names = [f["feature_name"] for f in selected_rc["top_features"][:10]]
        metric = (
            "statistic"
            if "statistic" in selected_rc["top_features"][0]
            else "mean_shift"
        )
        values = [f[metric] for f in selected_rc["top_features"][:10]]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(feature_names, values, color="steelblue")
        ax.set_xlabel(metric.replace("_", " ").title())
        ax.set_ylabel("Feature")
        ax.set_title("Top Drift Features")
        ax.grid(True, alpha=0.3, axis="x")

        st.pyplot(fig)
        plt.close()

        # Distribution comparison for selected feature
        selected_feature = st.selectbox("Select Feature for Distribution", feature_names)

        feat_idx = [
            f["feature_idx"]
            for f in selected_rc["top_features"]
            if f["feature_name"] == selected_feature
        ][0]

        fig, ax = plt.subplots(figsize=(10, 6))

        ref_data = selected_rc["reference"][:, feat_idx]
        curr_data = selected_rc["current"][:, feat_idx]

        all_data = np.concatenate([ref_data, curr_data])
        bin_edges = np.histogram_bin_edges(all_data, bins=30)

        ax.hist(ref_data, bins=bin_edges, alpha=0.5, label="reference", color="steelblue", density=True)
        ax.hist(curr_data, bins=bin_edges, alpha=0.5, label="current", color="orange", density=True)

        ax.set_xlabel("Value")
        ax.set_ylabel("Density")
        ax.set_title(f"Distribution Comparison: {selected_feature}")
        ax.legend()
        ax.grid(True, alpha=0.3)

        st.pyplot(fig)
        plt.close()

    # Export options
    st.subheader("Export Results")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Save Alarms CSV"):
            alarm_records = []
            for method in results["alarms"].keys():
                for i, alarm in enumerate(results["alarms"][method]):
                    alarm_records.append(
                        {
                            "window_idx": results["window_indices"][i],
                            "method": method,
                            "score": results["scores"][method][i],
                            "alarm": alarm,
                        }
                    )

            df = pd.DataFrame(alarm_records)
            csv = df.to_csv(index=False)
            st.download_button(
                "Download Alarms CSV",
                csv,
                "alarms.csv",
                "text/csv",
            )

    with col2:
        if results["root_causes"] and st.button("Save Root Cause CSV"):
            records = []
            for rc in results["root_causes"]:
                for feat in rc["top_features"]:
                    records.append(
                        {
                            "window_idx": rc["window_idx"],
                            "method": rc["method"],
                            **feat,
                        }
                    )

            df = pd.DataFrame(records)
            csv = df.to_csv(index=False)
            st.download_button(
                "Download Root Cause CSV",
                csv,
                "root_cause.csv",
                "text/csv",
            )


if __name__ == "__main__":
    main()
