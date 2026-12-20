"""
SafeSense Experimental Validation & Evidence Suite
Validates Section IV & V of the SafeSense paper:
1. Multimodal Ablation Study (Table II): Motion-Only, Voice-Only, Voice+Motion, 3-Signal, 4-Signal
2. 5-Scenario Confounding-Activity Benchmark (Gym, Concert, Sports, Amusement Ride, Commute)
3. Graceful Degradation under Single-Sensor Dropouts
4. SHAP-Based Multimodal Interpretability
5. Per-Window Inference Latency (< 150 ms target)
6. DTN Store-Carry-Forward Relay Simulation
"""

from __future__ import annotations

import os
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import roc_curve

from safesense_model import SafeSenseFusionModel, extract_window_features

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

WINDOW_LEN = 20  # W = 20 s (within 10-30 s specified in Section III-C)


def _clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def generate_window(rng: np.random.Generator, scenario: str) -> dict[str, np.ndarray]:
    """Generate a 20-second temporal sequence (1 Hz) for a given scenario."""
    t = np.linspace(0, 1, WINDOW_LEN)
    noise = lambda s=0.06: rng.normal(0, s, WINDOW_LEN)

    if scenario == "emergency_assault":
        # Distress vocalization -> sudden struggle -> route deviation -> non-response
        v = _clip01(0.25 + 0.55 * (1 / (1 + np.exp(-6 * (t - 0.25)))) + noise(0.14))
        m = _clip01(0.20 + 0.60 * (1 / (1 + np.exp(-7 * (t - 0.40)))) + noise(0.14))
        d = _clip01(0.15 + 0.45 * t + noise(0.12))
        u = _clip01(0.25 + 0.55 * (1 / (1 + np.exp(-7 * (t - 0.55)))) + noise(0.12))
    elif scenario == "emergency_abduction":
        # Route deviation + sustained non-response + intermittent distress/motion
        v = _clip01(0.35 + 0.35 * np.sin(6 * t) ** 2 + noise(0.15))
        m = _clip01(0.35 + 0.30 * t + noise(0.15))
        d = _clip01(0.30 + 0.55 * (1 / (1 + np.exp(-6 * (t - 0.30)))) + noise(0.12))
        u = _clip01(0.40 + 0.45 * (1 / (1 + np.exp(-6 * (t - 0.40)))) + noise(0.12))
    elif scenario == "emergency_fall":
        # Sudden impact spike + sustained non-response
        impact = np.exp(-((t - 0.35) ** 2) / 0.02)
        v = _clip01(0.20 + 0.40 * impact + noise(0.14))
        m = _clip01(0.15 + 0.75 * impact + noise(0.12))
        d = _clip01(0.10 + 0.20 * rng.random() + noise(0.10))
        u = _clip01(0.20 + 0.65 * (1 / (1 + np.exp(-8 * (t - 0.45)))) + noise(0.12))
    elif scenario == "normal_baseline":
        v = _clip01(0.10 + noise(0.08))
        m = _clip01(0.14 + noise(0.08))
        d = _clip01(0.08 + noise(0.06))
        u = _clip01(0.12 + noise(0.08))
    elif scenario == "confound_gym":
        # High repetitive motion, moderate voice, normal location, often phone in pocket (high u)
        v = _clip01(0.22 + noise(0.12))
        m = _clip01(0.65 + 0.20 * np.sin(10 * t) + noise(0.12))
        d = _clip01(0.10 + noise(0.06))
        u_base = 0.70 if rng.random() < 0.45 else 0.18
        u = _clip01(u_base + noise(0.12))
    elif scenario == "confound_concert":
        # High acoustic energy, moderate motion, familiar/expected venue, often phone in pocket
        v = _clip01(0.70 + 0.15 * np.sin(8 * t) + noise(0.12))
        m = _clip01(0.38 + 0.15 * np.cos(6 * t) + noise(0.12))
        d = _clip01(0.16 + noise(0.08))
        u_base = 0.68 if rng.random() < 0.45 else 0.20
        u = _clip01(u_base + noise(0.12))
    elif scenario == "confound_sports":
        # High voice + high motion bursts, normal venue, often phone in bag/pocket
        v = _clip01(0.65 + 0.20 * np.sin(7 * t) + noise(0.12))
        m = _clip01(0.60 + 0.20 * np.cos(9 * t) + noise(0.12))
        d = _clip01(0.14 + noise(0.08))
        u_base = 0.72 if rng.random() < 0.45 else 0.18
        u = _clip01(u_base + noise(0.12))
    elif scenario == "confound_amusement_ride":
        # High motion + high screams + temporary spatial displacement, often hands-free (high u)
        v = _clip01(0.70 + 0.15 * np.sin(9 * t) + noise(0.12))
        m = _clip01(0.72 + 0.15 * np.cos(11 * t) + noise(0.12))
        d = _clip01(0.38 + 0.20 * np.sin(4 * t) + noise(0.10))
        u_base = 0.65 if rng.random() < 0.40 else 0.16
        u = _clip01(u_base + noise(0.12))
    elif scenario == "confound_commute":
        # Occasional motion/location bumps, low voice, sometimes phone unattended
        v = _clip01(0.16 + noise(0.10))
        m = _clip01(0.30 + 0.25 * np.exp(-((t - 0.5) ** 2) / 0.03) + noise(0.10))
        d = _clip01(0.28 + 0.15 * t + noise(0.08))
        u_base = 0.65 if rng.random() < 0.35 else 0.14
        u = _clip01(u_base + noise(0.10))
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    return {"v": v, "m": m, "d": d, "u": u}


def build_dataset(
    seed: int, n_per_class: int = 240
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    rng = np.random.default_rng(seed)
    pos_scenarios = ["emergency_assault", "emergency_abduction", "emergency_fall"]
    neg_scenarios = [
        "normal_baseline",
        "confound_gym",
        "confound_concert",
        "confound_sports",
        "confound_amusement_ride",
        "confound_commute",
    ]
    X_list, y_list, scen_list = [], [], []
    feature_names: list[str] = []

    for sc in pos_scenarios:
        for _ in range(n_per_class // len(pos_scenarios)):
            feats, feature_names = extract_window_features(generate_window(rng, sc))
            X_list.append(feats)
            y_list.append(1)
            scen_list.append(sc)

    for sc in neg_scenarios:
        for _ in range(n_per_class // len(neg_scenarios)):
            feats, feature_names = extract_window_features(generate_window(rng, sc))
            X_list.append(feats)
            y_list.append(0)
            scen_list.append(sc)

    return np.vstack(X_list), np.array(y_list, dtype=int), scen_list, feature_names


def simulate_dtn_relay(
    n_trials: int = 200, n_nodes: int = 18, seed: int = 123
) -> dict[str, float]:
    """
    Simulate DTN Store-Carry-Forward alert dissemination (Section III-D & V-C)
    under intermittent connectivity (only 15% of nodes have internet at any time).
    """
    rng = np.random.default_rng(seed)
    delivered = 0
    delays = []
    total_transmissions = 0
    suppressed_duplicates = 0

    for _ in range(n_trials):
        infected = {0}  # Node 0 originates the alert
        internet_nodes = set(rng.choice(n_nodes, size=max(2, int(0.15 * n_nodes)), replace=False))
        delivered_this_trial = False
        for step in range(1, 31):  # Up to 30 opportunistic contact rounds (e.g. 10 s/round)
            new_infected = set(infected)
            for node in infected:
                # Each carrier encounters 1-2 nearby SafeSense peers via BLE/Wi-Fi Direct
                peers = rng.choice(n_nodes, size=rng.integers(1, 3), replace=False)
                for p in peers:
                    if p in infected:
                        suppressed_duplicates += 1  # Duplicate event ID suppressed
                    else:
                        total_transmissions += 1
                        new_infected.add(int(p))
            infected = new_infected
            if infected & internet_nodes:
                delivered += 1
                delays.append(step * 10.0)  # seconds
                delivered_this_trial = True
                break
        if not delivered_this_trial:
            pass

    total_attempts = total_transmissions + suppressed_duplicates
    return {
        "delivery_ratio": round(delivered / n_trials, 4),
        "mean_multihop_delay_s": round(float(np.mean(delays)) if delays else 0.0, 2),
        "duplicate_suppression_rate": round(suppressed_duplicates / max(total_attempts, 1), 4),
    }


def main() -> None:
    # Non-overlapping train, validation, and test splits
    X_train, y_train, _, feat_names = build_dataset(seed=101, n_per_class=600)
    X_val, y_val, _, _ = build_dataset(seed=202, n_per_class=300)
    X_test, y_test, test_scens, _ = build_dataset(seed=303, n_per_class=600)

    configs = {
        "Motion-Only": ("m",),
        "Voice-Only": ("v",),
        "Voice + Motion": ("v", "m"),
        "Three-Signal Fusion": ("v", "m", "d"),
        "Four-Signal SafeSense": ("v", "m", "d", "u"),
    }

    ablation_rows = []
    confound_rows = []
    trained_models: dict[str, SafeSenseFusionModel] = {}

    confound_names = [
        "confound_gym",
        "confound_concert",
        "confound_sports",
        "confound_amusement_ride",
        "confound_commute",
    ]
    test_scens_arr = np.array(test_scens)

    for name, mods in configs.items():
        model = SafeSenseFusionModel(active_modalities=mods)
        model.fit(X_train, y_train, X_val, y_val, feat_names)
        metrics = model.evaluate(X_test, y_test, feat_names)
        ablation_rows.append({"Configuration": name, **metrics})
        trained_models[name] = model

        scores = model.predict_risk_score(X_test, feat_names)
        preds = (scores >= model.tau_2).astype(int)
        c_row = {"Configuration": name}
        for c_sc in confound_names:
            mask = test_scens_arr == c_sc
            c_row[c_sc.replace("confound_", "")] = float(np.mean(preds[mask]))
        confound_rows.append(c_row)

    ablation_df = pd.DataFrame(ablation_rows)
    confound_df = pd.DataFrame(confound_rows)

    print("\n=== TABLE II: MULTIMODAL ABLATION EVALUATION ===")
    print(ablation_df.to_string(index=False))
    print("\n=== 5-SCENARIO CONFOUNDING-ACTIVITY FALSE POSITIVE RATE (FPR) ===")
    print(confound_df.to_string(index=False))

    # Graceful degradation test on Four-Signal SafeSense (GPS/Location dropout)
    safesense = trained_models["Four-Signal SafeSense"]
    X_drop_gps = X_test.copy()
    d_cols = [i for i, n in enumerate(feat_names) if n.startswith("d_")]
    for idx in d_cols:
        if feat_names[idx] == "d_missing":
            X_drop_gps[:, idx] = 1.0
        else:
            X_drop_gps[:, idx] = 0.0
    gps_drop_metrics = safesense.evaluate(X_drop_gps, y_test, feat_names)
    print("\n=== GRACEFUL DEGRADATION (100% GPS/Location Dropout) ===")
    print(gps_drop_metrics)

    # On-device inference latency benchmark (per-window)
    latencies_ms = []
    for i in range(200):
        t0 = time.perf_counter()
        _ = safesense.predict_risk_score(X_test[i : i + 1], feat_names)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_lat = float(np.mean(latencies_ms))
    p95_lat = float(np.percentile(latencies_ms, 95))
    print(f"\n=== INFERENCE LATENCY (Target < 150 ms) ===")
    print(f"Mean: {mean_lat:.3f} ms | P95: {p95_lat:.3f} ms")

    # DTN Store-Carry-Forward Simulation
    dtn_metrics = simulate_dtn_relay()
    print("\n=== DTN STORE-CARRY-FORWARD SIMULATION ===")
    print(dtn_metrics)

    # SHAP-based interpretability
    explainer = shap.TreeExplainer(safesense.model)
    shap_vals = explainer.shap_values(X_test[:300])
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    modality_imp = {}
    for mod, label in [("v", "Voice"), ("m", "Motion"), ("d", "Location"), ("u", "Interaction")]:
        idx = [i for i, n in enumerate(feat_names) if n.startswith(f"{mod}_")]
        modality_imp[label] = float(np.sum(mean_abs_shap[idx]))
    total_shap = sum(modality_imp.values())
    modality_share = {k: round(v / total_shap * 100, 1) for k, v in modality_imp.items()}
    print("\n=== SHAP MODALITY CONTRIBUTION (%) ===")
    print(modality_share)

    # Save metrics JSON
    summary = {
        "ablation": ablation_rows,
        "confounding_fpr": confound_rows,
        "gps_dropout": gps_drop_metrics,
        "latency_ms": {"mean": round(mean_lat, 3), "p95": round(p95_lat, 3)},
        "dtn": dtn_metrics,
        "shap_share_pct": modality_share,
    }
    with open(os.path.join(RESULTS_DIR, "validation_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Plot 1: ROC Curves
    plt.figure(figsize=(7, 5))
    for name, model in trained_models.items():
        scores = model.predict_risk_score(X_test, feat_names)
        fpr, tpr, _ = roc_curve(y_test, scores)
        auc_val = ablation_df.loc[ablation_df["Configuration"] == name, "roc_auc"].values[0]
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("SafeSense Multimodal Ablation: ROC Curves")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_ablation.png"), dpi=150)
    plt.close()

    # Plot 2: Confounding-Activity FPR Comparison
    ax = confound_df.set_index("Configuration").T.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("False Positive Rate (FPR)")
    ax.set_title("False-Positive Resistance Across 5 Confounding Scenarios")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confounding_fpr.png"), dpi=150)
    plt.close()

    # Plot 3: SHAP Modality Contribution
    plt.figure(figsize=(6, 4))
    plt.bar(modality_share.keys(), modality_share.values(), color=["#2b6cb0", "#38a169", "#d69e2e", "#e53e3e"])
    plt.ylabel("SHAP Contribution (%)")
    plt.title("SafeSense Multimodal Risk Fusion: SHAP Modality Share")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "shap_modalities.png"), dpi=150)
    plt.close()

    print(f"\nSaved metrics and plots to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
