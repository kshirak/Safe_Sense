"""
SafeSense: Context-Aware Risk Assessment Framework — Reference Implementation & Evidence Model
Implements Section III (B, C, D) & Section IV of the SafeSense paper:
- Four-modality temporal windowing (Voice v_k, Motion m_k, Location d_k, Interaction u_k)
- Temporal summary function phi(.) with missing-value indicators (Eq. 1)
- XGBoost-based multimodal risk fusion (Eq. 2)
- Three-tier risk escalation policy with validation-tuned thresholds tau_1, tau_2 (Eq. 3)
"""

from __future__ import annotations

import numpy as np
import xgboost as xgb
from sklearn.metrics import f1_score, recall_score, roc_auc_score, confusion_matrix

MODALITIES = ("v", "m", "d", "u")
STAT_NAMES = ("mean", "peak", "latest", "roc", "missing")


def extract_window_features(
    window_signals: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    """
    Compute the unified multimodal feature vector X_t = [phi(v), phi(m), phi(d), phi(u)]
    over a sliding window (t - W, t] (Eq. 1).

    Each modality array has shape (T,) and may contain NaN for sensor dropouts.
    Returns (feature_vector, feature_names).
    """
    feats: list[float] = []
    names: list[str] = []
    for mod in MODALITIES:
        arr = np.asarray(window_signals[mod], dtype=np.float64)
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            mean_val, peak_val, latest_val, roc_val, missing_flag = 0.0, 0.0, 0.0, 0.0, 1.0
        else:
            mean_val = float(np.mean(valid))
            peak_val = float(np.max(valid))
            latest_val = float(valid[-1])
            roc_val = float(valid[-1] - valid[0]) / max(len(valid) - 1, 1)
            missing_flag = float(np.mean(np.isnan(arr)))
        feats.extend([mean_val, peak_val, latest_val, roc_val, missing_flag])
        names.extend([f"{mod}_{s}" for s in STAT_NAMES])
    return np.array(feats, dtype=np.float32), names


class SafeSenseFusionModel:
    """XGBoost-based multimodal risk fusion model with 3-tier escalation."""

    def __init__(
        self,
        active_modalities: tuple[str, ...] = MODALITIES,
        n_estimators: int = 160,
        max_depth: int = 4,
        learning_rate: float = 0.06,
        random_state: int = 42,
    ) -> None:
        self.active_modalities = active_modalities
        self.random_state = random_state
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.80,
            colsample_bytree=0.75,
            min_child_weight=3,
            reg_lambda=1.5,
            reg_alpha=0.2,
            eval_metric="logloss",
            early_stopping_rounds=20,
            random_state=random_state,
            n_jobs=1,
        )
        self.tau_1: float = 0.35
        self.tau_2: float = 0.70

    def _slice_features(self, X: np.ndarray, feature_names: list[str]) -> np.ndarray:
        idx = [
            i
            for i, name in enumerate(feature_names)
            if name.split("_")[0] in self.active_modalities
        ]
        return X[:, idx]

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: list[str],
    ) -> None:
        X_tr = self._slice_features(X_train, feature_names)
        X_va = self._slice_features(X_val, feature_names)
        self.model.fit(X_tr, y_train, eval_set=[(X_va, y_val)], verbose=False)

        # Validation-tuned thresholds tau_2 (High Risk) and tau_1 (Medium Risk)
        val_probs = self.model.predict_proba(X_va)[:, 1]
        best_tau2, best_f1 = 0.50, -1.0
        for cand in np.linspace(0.30, 0.85, 56):
            preds = (val_probs >= cand).astype(int)
            score = f1_score(y_val, preds, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_tau2 = float(cand)
        self.tau_2 = round(best_tau2, 2)

        # Tune tau_1 (< tau_2) to maximize recall for silent confirmation while keeping FPR <= 0.10
        best_tau1 = max(0.15, round(self.tau_2 * 0.5, 2))
        best_rec = -1.0
        for cand in np.linspace(0.10, max(0.12, self.tau_2 - 0.05), 35):
            preds = (val_probs >= cand).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_val, preds, labels=[0, 1]).ravel()
            fpr = fp / max(fp + tn, 1)
            rec = recall_score(y_val, preds, zero_division=0)
            if fpr <= 0.10 and rec > best_rec:
                best_rec = rec
                best_tau1 = float(cand)
        self.tau_1 = round(min(best_tau1, self.tau_2 - 0.05), 2)

    def predict_risk_score(self, X: np.ndarray, feature_names: list[str]) -> np.ndarray:
        X_sub = self._slice_features(X, feature_names)
        return self.model.predict_proba(X_sub)[:, 1]

    def escalate(self, scores: np.ndarray) -> np.ndarray:
        """Apply Eq. 3 three-tier escalation: 0=Low, 1=Medium, 2=High."""
        tiers = np.zeros_like(scores, dtype=int)
        tiers[(scores >= self.tau_1) & (scores < self.tau_2)] = 1
        tiers[scores >= self.tau_2] = 2
        return tiers

    def evaluate(
        self, X: np.ndarray, y: np.ndarray, feature_names: list[str]
    ) -> dict[str, float]:
        scores = self.predict_risk_score(X, feature_names)
        preds = (scores >= self.tau_2).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
        fpr = fp / max(fp + tn, 1)
        return {
            "recall": float(recall_score(y, preds, zero_division=0)),
            "f1": float(f1_score(y, preds, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, scores)),
            "fpr": float(fpr),
            "tau_1": self.tau_1,
            "tau_2": self.tau_2,
        }
