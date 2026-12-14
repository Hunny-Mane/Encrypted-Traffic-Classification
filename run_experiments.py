"""
Reproducible experimental suite for Encrypted Traffic Classification
with Tree-Path Explainability, Feature Ablations, Generalization Stress Tests,
and Calibrated Abstention Analysis.

Usage:
    python run_experiments.py

Outputs:
    report_assets/experiment_results.json
    report_assets/fig1_architecture.png ... fig6_explainability_errorprop.png
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Tuple

_conda_bin = os.path.join(os.environ.get("CONDA_PREFIX", ""), "Library", "bin")
if os.name == "nt" and os.environ.get("CONDA_PREFIX") and os.path.isdir(_conda_bin):
    os.add_dll_directory(_conda_bin)
    os.environ["PATH"] = _conda_bin + os.pathsep + os.environ.get("PATH", "")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 8))

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelBinarizer, StandardScaler

RANDOM_STATE = 42
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(PROJECT_DIR, "Darknet.CSV")
OUT_DIR = os.path.join(PROJECT_DIR, "report_assets")

LEAKAGE_COLS = ["Flow ID", "Src IP", "Dst IP", "Timestamp", "Label.1"]
WIN_COLS = ["FWD Init Win Bytes", "Bwd Init Win Bytes"]
CONFIG_COLS = WIN_COLS + [
    "Src Port",
    "Dst Port",
    "Protocol",
    "Fwd Seg Size Min",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd PSH Flags",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
]


def load_clean_dataset() -> Tuple[
    pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, Dict[str, Any]
]:
    """Load Darknet.CSV, deduplicate before splitting, and extract clean matrices + metadata."""
    df_raw = pd.read_csv(DATA_PATH)
    raw_shape = list(df_raw.shape)

    df = df_raw.drop_duplicates().copy().reset_index(drop=True)
    duplicates_removed = int(raw_shape[0] - len(df))

    y4 = df["Label"].copy()
    y3 = df["Label"].replace({"Non-Tor": "Regular", "NonVPN": "Regular"}).copy()
    y_bin = df["Label"].replace(
        {"Non-Tor": "Regular", "NonVPN": "Regular", "VPN": "Tunneled", "Tor": "Tunneled"}
    ).copy()

    src_ip = df["Src IP"].copy()
    # Parse DD/MM/YYYY -> YYYY-MM-DD for exact chronological sorting
    raw_dates = df["Timestamp"].astype(str).str.split(" ").str[0]
    iso_dates = pd.to_datetime(raw_dates, format="%d/%m/%Y").dt.strftime("%Y-%m-%d")

    drop_cols = [c for c in LEAKAGE_COLS + ["Label"] if c in df.columns]
    X = df.drop(columns=drop_cols).copy()

    const_cols = [c for c in X.columns if X[c].nunique() <= 1]
    X.drop(columns=const_cols, inplace=True)

    inf_count = int(np.isinf(X.to_numpy(dtype=np.float64)).sum())
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    missing_total = int(X.isnull().sum().sum())

    # Forensics for dataset & artifact analysis
    unique_ips_by_4class = {k: int(src_ip[y4 == k].nunique()) for k in sorted(y4.unique())}
    unique_ips_by_3class = {k: int(src_ip[y3 == k].nunique()) for k in sorted(y3.unique())}

    ip_sets_4 = {k: set(src_ip[y4 == k].unique()) for k in sorted(y4.unique())}
    ip_overlap_4 = {}
    keys_4 = sorted(ip_sets_4.keys())
    for i in range(len(keys_4)):
        for j in range(i + 1, len(keys_4)):
            a, b = keys_4[i], keys_4[j]
            ip_overlap_4[f"{a} & {b}"] = int(len(ip_sets_4[a] & ip_sets_4[b]))

    date_sets_4 = {k: sorted(iso_dates[y4 == k].unique().tolist()) for k in keys_4}
    non_tor_nonvpn_date_overlap = int(len(set(date_sets_4["Non-Tor"]) & set(date_sets_4["NonVPN"])))

    top_fwd_win = {}
    top_bwd_win = {}
    for k in keys_4:
        mask = y4 == k
        n_k = int(mask.sum())
        fwd_vc = df.loc[mask, "FWD Init Win Bytes"].value_counts().head(3)
        bwd_vc = df.loc[mask, "Bwd Init Win Bytes"].value_counts().head(3)
        top_fwd_win[k] = [
            {"value": int(val), "count": int(cnt), "pct": float(cnt / n_k)}
            for val, cnt in fwd_vc.items()
        ]
        top_bwd_win[k] = [
            {"value": int(val), "count": int(cnt), "pct": float(cnt / n_k)}
            for val, cnt in bwd_vc.items()
        ]

    forensics = {
        "raw_rows": int(raw_shape[0]),
        "raw_cols": int(raw_shape[1]),
        "duplicates_removed": duplicates_removed,
        "unique_rows": int(len(df)),
        "dropped_leakage_cols": [c for c in LEAKAGE_COLS if c in df_raw.columns],
        "constant_cols_count": int(len(const_cols)),
        "constant_cols": const_cols,
        "inf_values": inf_count,
        "missing_values_after_inf": missing_total,
        "final_feature_count": int(X.shape[1]),
        "class_counts_4class": {k: int(v) for k, v in y4.value_counts().items()},
        "class_counts_3class": {k: int(v) for k, v in y3.value_counts().items()},
        "class_counts_binary": {k: int(v) for k, v in y_bin.value_counts().items()},
        "unique_src_ip_4class": unique_ips_by_4class,
        "unique_src_ip_3class": unique_ips_by_3class,
        "src_ip_overlap_4class": ip_overlap_4,
        "non_tor_vs_nonvpn_date_overlap": non_tor_nonvpn_date_overlap,
        "dates_4class": {k: {"count": len(v), "dates": v} for k, v in date_sets_4.items()},
        "top_fwd_init_win": top_fwd_win,
        "top_bwd_init_win": top_bwd_win,
        "dominant_ip_share_3class": {
            k: {
                "top_ip": str(src_ip[y3 == k].value_counts().index[0]),
                "top_count": int(src_ip[y3 == k].value_counts().iloc[0]),
                "share": float(src_ip[y3 == k].value_counts().iloc[0] / (y3 == k).sum()),
            }
            for k in sorted(y3.unique())
        },
    }

    return X, y4, y3, y_bin, src_ip, iso_dates, forensics


def build_feature_tiers(all_cols: List[str]) -> Dict[str, List[str]]:
    """Construct nested feature subsets for TCP configuration & OS-artifact ablations."""
    tier0 = list(all_cols)
    tier1 = [c for c in all_cols if c not in WIN_COLS]
    tier2 = [c for c in all_cols if c not in CONFIG_COLS]
    tier3 = [
        c
        for c in all_cols
        if any(k in c for k in ["Packet Length", "Packet Size", "IAT", "Idle", "Flow Duration"])
    ]
    return {
        "Full (64)": tier0,
        "No TCP Init Win (62)": tier1,
        "No Config/Ports/Flags (50)": tier2,
        "Size & Timing Core (33)": tier3,
    }


def make_rf_pipeline() -> Pipeline:
    """Create median-imputed Random Forest pipeline matching baseline hyperparameters."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=25,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def compute_multiclass_fpr(cm: np.ndarray, classes: List[str]) -> Tuple[Dict[str, float], float]:
    """Compute per-class false positive rate and macro average FPR from confusion matrix."""
    total = cm.sum()
    per_class_fpr = {}
    for idx, cls_name in enumerate(classes):
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        tn = total - tp - fp - fn
        per_class_fpr[cls_name] = float(fp / max(1, fp + tn))
    macro_fpr = float(np.mean(list(per_class_fpr.values())))
    return per_class_fpr, macro_fpr


def evaluate_cv(
    estimator: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    classes: List[str],
    collect_oof: bool = False,
) -> Dict[str, Any]:
    """Evaluate a pipeline across pre-computed CV folds with strict train-only preprocessing."""
    fold_metrics: List[Dict[str, Any]] = []
    n_samples = len(y)
    oof_preds = np.empty(n_samples, dtype=object) if collect_oof else None
    oof_probs = np.zeros((n_samples, len(classes)), dtype=np.float64) if collect_oof else None

    for tr_idx, te_idx in cv_splits:
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

        est = clone(estimator)
        t0 = time.time()
        est.fit(X_tr, y_tr)
        fit_s = time.time() - t0

        t1 = time.time()
        preds = est.predict(X_te)
        pred_s = time.time() - t1

        probs = est.predict_proba(X_te) if hasattr(est, "predict_proba") else None
        if probs is not None:
            # Align column order cleanly
            est_classes = list(est.classes_)
            if est_classes != classes:
                col_map = [est_classes.index(c) for c in classes]
                probs = probs[:, col_map]

        if collect_oof:
            oof_preds[te_idx] = preds
            if probs is not None:
                oof_probs[te_idx] = probs

        acc = float(accuracy_score(y_te, preds))
        macro_f1 = float(f1_score(y_te, preds, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_te, preds, average="weighted", zero_division=0))
        cm = confusion_matrix(y_te, preds, labels=classes)
        _, macro_fpr = compute_multiclass_fpr(cm, classes)

        pr, rc, f1_arr, _ = precision_recall_fscore_support(
            y_te, preds, labels=classes, zero_division=0
        )
        per_cls = {
            cls_name: {
                "precision": float(pr[i]),
                "recall": float(rc[i]),
                "f1": float(f1_arr[i]),
            }
            for i, cls_name in enumerate(classes)
        }

        roc_auc = np.nan
        if probs is not None:
            try:
                if len(classes) == 2:
                    pos_idx = classes.index("Tunneled") if "Tunneled" in classes else 1
                    roc_auc = float(roc_auc_score((y_te == classes[pos_idx]).astype(int), probs[:, pos_idx]))
                else:
                    lb = LabelBinarizer().fit(classes)
                    y_bin = lb.transform(y_te)
                    roc_auc = float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"))
            except Exception:
                roc_auc = np.nan

        fold_metrics.append(
            {
                "acc": acc,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "macro_fpr": macro_fpr,
                "roc_auc": roc_auc,
                "fit_s": fit_s,
                "pred_s": pred_s,
                "per_class": per_cls,
            }
        )

    def agg(key: str) -> Dict[str, float]:
        vals = [fm[key] for fm in fold_metrics if not np.isnan(fm[key])]
        if not vals:
            return {"mean": float("nan"), "std": float("nan")}
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}

    per_class_agg = {}
    for c in classes:
        per_class_agg[c] = {}
        for m in ["precision", "recall", "f1"]:
            vals = [fm["per_class"][c][m] for fm in fold_metrics]
            per_class_agg[c][m] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }

    out: Dict[str, Any] = {
        "n_folds": len(cv_splits),
        "acc": agg("acc"),
        "macro_f1": agg("macro_f1"),
        "weighted_f1": agg("weighted_f1"),
        "macro_fpr": agg("macro_fpr"),
        "roc_auc": agg("roc_auc"),
        "fit_s": agg("fit_s"),
        "pred_s": agg("pred_s"),
        "per_class": per_class_agg,
        "folds": fold_metrics,
    }

    if collect_oof:
        oof_cm = confusion_matrix(y, oof_preds, labels=classes)
        oof_pr, oof_rc, oof_f1, oof_sup = precision_recall_fscore_support(
            y, oof_preds, labels=classes, zero_division=0
        )
        oof_fpr, oof_macro_fpr = compute_multiclass_fpr(oof_cm, classes)
        out["oof_summary"] = {
            "acc": float(accuracy_score(y, oof_preds)),
            "macro_f1": float(f1_score(y, oof_preds, average="macro")),
            "macro_fpr": oof_macro_fpr,
            "confusion_matrix": oof_cm.tolist(),
            "classes": classes,
            "per_class": {
                cls_name: {
                    "precision": float(oof_pr[i]),
                    "recall": float(oof_rc[i]),
                    "f1": float(oof_f1[i]),
                    "fpr": float(oof_fpr[cls_name]),
                    "support": int(oof_sup[i]),
                }
                for i, cls_name in enumerate(classes)
            },
        }
        return out, oof_preds, oof_probs

    return out


def compute_ece_and_brier(y_true: np.ndarray, probs: np.ndarray, classes: List[str], n_bins: int = 10) -> Dict[str, Any]:
    """Compute multi-class Brier score and Expected Calibration Error (ECE)."""
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[val] for val in y_true])
    y_onehot = np.eye(len(classes))[y_idx]

    brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))
    conf = np.max(probs, axis=1)
    pred_idx = np.argmax(probs, axis=1)
    correct = (pred_idx == y_idx).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats = []
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (conf >= bins[i]) & (conf < bins[i + 1])
        else:
            mask = (conf >= bins[i]) & (conf <= bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(conf[mask].mean())
            avg_acc = float(correct[mask].mean())
            ece += (cnt / len(conf)) * abs(avg_acc - avg_conf)
            bin_stats.append(
                {
                    "bin_low": float(bins[i]),
                    "bin_high": float(bins[i + 1]),
                    "count": cnt,
                    "avg_conf": avg_conf,
                    "avg_acc": avg_acc,
                }
            )
    return {"brier_score": brier, "ece": float(ece), "bins": bin_stats}


def exact_rf_tree_contributions(rf: RandomForestClassifier, x_row: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute exact additive feature contributions across all trees (Saabas decomposition).
    Guaranteed identity: base_prior + sum_j(contrib[j, k]) == rf.predict_proba(x_row)[k].
    """
    n_classes = len(rf.classes_)
    n_feat = x_row.shape[0]
    total_base = np.zeros(n_classes, dtype=np.float64)
    total_contrib = np.zeros((n_feat, n_classes), dtype=np.float64)
    x_2d = x_row.reshape(1, -1)

    for est in rf.estimators_:
        t = est.tree_
        vals = t.value[:, 0, :]
        probs = vals / vals.sum(axis=1, keepdims=True)
        path = est.decision_path(x_2d).indices
        total_base += probs[path[0]]
        for k in range(len(path) - 1):
            parent = path[k]
            child = path[k + 1]
            feat = t.feature[parent]
            total_contrib[feat] += probs[child] - probs[parent]

    n_trees = len(rf.estimators_)
    return total_base / n_trees, total_contrib / n_trees


def format_naive_vs_calibrated(
    flow_id: int,
    true_label: str,
    pred_label: str,
    prob_dict: Dict[str, float],
    top_pos: List[Tuple[str, float, float]],
    top_neg: List[Tuple[str, float, float]],
    conf_thresh: float = 0.85,
    margin_thresh: float = 0.30,
) -> Dict[str, Any]:
    """Generate side-by-side Naive v1 (uncalibrated) and Calibrated v2 (policy-neutral) outputs."""
    sorted_probs = sorted(prob_dict.values(), reverse=True)
    max_p = sorted_probs[0]
    margin = sorted_probs[0] - sorted_probs[1]
    abstained = bool((max_p < conf_thresh) or (margin < margin_thresh))

    pos_names = ", ".join(f"{name} (+{contrib:.3f})" for name, contrib, _ in top_pos[:2])
    naive_v1 = (
        f"INCIDENT SUMMARY: Classified flow (Index {flow_id}) confirmed as {pred_label} traffic. "
        f"Key transport-layer drivers pushing this classification are {pos_names}. "
        f"SECURITY IMPLICATION: Unauthorized {pred_label} connections may bypass egress perimeter "
        f"filtering, indicating potential data exfiltration or circumvented network policy. "
        f"RECOMMENDED SOC ACTION: Cross-reference source IP against active VPN/Tor gateway lists, "
        f"verify user session credentials, and isolate host if connection was unsanctioned."
    )

    if abstained:
        status = "ABSTAIN / UNCERTAIN CLASSIFICATION"
        calibrated_v2 = (
            f"TRIAGE STATUS: UNCERTAIN (Predicted={pred_label}, P={max_p:.1%}, Margin={margin:.1%}; "
            f"below P>={conf_thresh:.0%} / Margin>={margin_thresh:.0%} gate). "
            f"TOP TRANSPORT DRIVERS: {pos_names}. "
            f"INTERPRETATION NOTE: Flow categorization indicates transport-layer protocol encapsulation "
            f"similarity rather than malicious intent or compromise. "
            f"RECOMMENDED NEXT STEP: Suppress automated containment; route to manual packet/endpoint "
            f"correlation before taking any policy action."
        )
    else:
        status = "ACCEPTED FOR POLICY AUDIT"
        calibrated_v2 = (
            f"TRIAGE STATUS: HIGH-CONFIDENCE CATEGORIZATION (Predicted={pred_label}, P={max_p:.1%}, "
            f"Margin={margin:.1%}). TOP TRANSPORT DRIVERS: {pos_names}. "
            f"POLICY NOTE: {pred_label} encryption is dual-use and does not itself indicate a security threat. "
            f"RECOMMENDED NEXT STEP: Verify whether {pred_label} software is authorized under organizational "
            f"acceptable-use policy; avoid automated host isolation without corroborating endpoint/threat alerts."
        )

    return {
        "flow_index": int(flow_id),
        "true_label": true_label,
        "predicted_label": pred_label,
        "probabilities": {k: float(v) for k, v in prob_dict.items()},
        "max_prob": float(max_p),
        "margin": float(margin),
        "abstained": abstained,
        "status": status,
        "top_positive_drivers": [
            {"feature": f, "tree_contrib": float(c), "actual_value": float(v)} for f, c, v in top_pos
        ],
        "top_negative_drivers": [
            {"feature": f, "tree_contrib": float(c), "actual_value": float(v)} for f, c, v in top_neg
        ],
        "naive_v1_output": naive_v1,
        "calibrated_v2_output": calibrated_v2,
    }


def make_figures(results: Dict[str, Any], oof_y3: pd.Series, oof_probs_3: np.ndarray, classes_3: List[str]) -> None:
    """Generate 6 high-resolution publication figures for the final report."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
        }
    )

    # --- Figure 1: System Architecture & Evaluation Pipeline ---
    fig, ax = plt.subplots(figsize=(11, 3.3), dpi=300)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.3)
    ax.axis("off")

    boxes = [
        (0.2, 1.55, 1.65, 1.1, "#1e3a5f", "1. Raw Dataset\nCIC-Darknet2020\n158,616 x 85"),
        (2.15, 1.55, 1.85, 1.1, "#2563eb", "2. Zero-Leak Clean\nDedup (-39,004)\nDrop IDs & Consts\n3-Class Merge"),
        (4.3, 1.55, 1.85, 1.1, "#1d4ed8", "3. Validation Regimes\n5-Fold Stratified CV\nHost-Disjoint (IP)\nDate-Disjoint + Ablation"),
        (6.45, 1.55, 1.8, 1.1, "#0f766e", "4. Classifier & Gate\nBalanced RF (100)\nTrain-Fit Imputer\nGate P>=0.85, M>=0.30"),
        (8.55, 1.55, 2.2, 1.1, "#7c2d12", "5. Explain & Audit\nTree-Path Attribution\nPolicy-Neutral LLM\n/ Abstain Escalation"),
    ]
    for x, y, w, h, col, txt in boxes:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1", facecolor=col, edgecolor="none"
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, color="white", ha="center", va="center", fontsize=8.5, fontweight="bold")

    arrow_xs = [(1.88, 2.12), (4.03, 4.27), (6.18, 6.42), (8.28, 8.52)]
    for x1, x2 in arrow_xs:
        ax.annotate("", xy=(x2, 2.1), xytext=(x1, 2.1), arrowprops=dict(arrowstyle="->", lw=2.0, color="#374151"))

    # Bottom governance bar
    gov = patches.FancyBboxPatch(
        (0.2, 0.25), 10.55, 0.85, boxstyle="round,pad=0.05,rounding_size=0.08", facecolor="#f1f5f9", edgecolor="#64748b", lw=1.2
    )
    ax.add_patch(gov)
    ax.text(
        5.475,
        0.675,
        "Methodological Safeguards Against Shortcut Learning & Error Propagation:\n"
        "Strict IP/Date Separation  |  TCP Window Ablation  |  Mutually Exclusive Taxonomy (Regular / VPN / Tor)  |  Dual-Use Policy Framing",
        color="#0f172a",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_architecture.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # --- Figure 2: Dataset Forensics (Taxonomy Merge & TCP Window OS Artifact) ---
    forensics = results["forensics"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.1), dpi=300)

    c4 = forensics["class_counts_4class"]
    labels4 = ["Non-Tor\n(ISCX-Tor16)", "NonVPN\n(ISCX-VPN16)", "VPN\n(ISCX-VPN16)", "Tor\n(ISCX-Tor16)"]
    vals4 = [c4["Non-Tor"], c4["NonVPN"], c4["VPN"], c4["Tor"]]
    cols4 = ["#475569", "#059669", "#2563eb", "#dc2626"]
    bars = ax1.bar(labels4, vals4, color=cols4, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, vals4):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 1200,
            f"{v:,}\n({v / forensics['unique_rows']:.1%})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax1.annotate(
        "Merged into\n'Regular' (95,514)\n0 shared dates",
        xy=(1.0, 26000),
        xytext=(1.42, 65000),
        ha="center",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e2e8f0", edgecolor="#475569"),
        arrowprops=dict(arrowstyle="->", color="#475569"),
    )
    ax1.set_ylim(0, 90000)
    ax1.set_ylabel("Unique Flows (n = 119,612)")
    ax1.set_title("(a) 4-Class Campaign Origin vs. 3-Class Reformulation")
    sns.despine(ax=ax1)

    # Panel (b): Dominant FWD Init Win Bytes share by class
    cls_order = ["Non-Tor", "NonVPN", "VPN", "Tor"]
    x_pos = np.arange(len(cls_order))
    w = 0.25
    val_14600 = []
    val_65535 = []
    val_zero = []
    for k in cls_order:
        items = {it["value"]: it["pct"] * 100 for it in forensics["top_fwd_init_win"][k]}
        val_zero.append(items.get(0, 0.0))
        val_14600.append(items.get(14600, 0.0))
        val_65535.append(items.get(65535, 0.0))

    b1 = ax2.bar(x_pos - w, val_zero, w, label="Win = 0 (UDP/Idle)", color="#64748b")
    b2 = ax2.bar(x_pos, val_14600, w, label="Win = 14,600 (Linux default)", color="#f59e0b")
    b3 = ax2.bar(x_pos + w, val_65535, w, label="Win = 65,535 (Win/Proxy OS)", color="#dc2626")
    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            if h > 1.0:
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(cls_order)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Share of Class Flows (%)")
    ax2.set_title("(b) Concentration of FWD Init Win Bytes Values")
    ax2.legend(loc="upper center", ncol=2, fontsize=8, frameon=True)
    sns.despine(ax=ax2)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_dataset_forensics.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # --- Figure 3: Feature Ablation & Generalization Stress Tests ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)

    tier_names = ["Full\n(64)", "No Init Win\n(62)", "No Config/Flags\n(50)", "Size & Timing\n(33)"]
    tier_keys = ["Full (64)", "No TCP Init Win (62)", "No Config/Ports/Flags (50)", "Size & Timing Core (33)"]
    ab4 = results["exp3_ablation_4class"]
    ab3 = results["exp3_ablation_3class"]

    x = np.arange(len(tier_keys))
    w = 0.26
    m4 = [ab4[k]["macro_f1"]["mean"] for k in tier_keys]
    s4 = [ab4[k]["macro_f1"]["std"] for k in tier_keys]
    m3 = [ab3[k]["macro_f1"]["mean"] for k in tier_keys]
    s3 = [ab3[k]["macro_f1"]["std"] for k in tier_keys]
    t3 = [ab3[k]["per_class"]["Tor"]["f1"]["mean"] for k in tier_keys]
    ts3 = [ab3[k]["per_class"]["Tor"]["f1"]["std"] for k in tier_keys]

    g1 = ax1.bar(x - w, m4, w, yerr=s4, capsize=3, label="4-Class Macro-F1", color="#94a3b8", edgecolor="black", lw=0.5)
    g2 = ax1.bar(x, m3, w, yerr=s3, capsize=3, label="3-Class Macro-F1", color="#2563eb", edgecolor="black", lw=0.5)
    g3 = ax1.bar(x + w, t3, w, yerr=ts3, capsize=3, label="3-Class Tor F1", color="#dc2626", edgecolor="black", lw=0.5)
    for grp, err_arr in ((g1, s4), (g2, s3), (g3, ts3)):
        for b, e in zip(grp, err_arr):
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + e + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.2, rotation=0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tier_names)
    ax1.set_ylim(0.70, 1.09)
    ax1.set_ylabel("5-Fold Stratified CV Score")
    ax1.set_title("(a) Ablation of TCP Window & Config Features")
    ax1.legend(loc="lower left", frameon=True)
    sns.despine(ax=ax1)

    # Panel (b): Generalization Regimes (3-Class Macro-F1 & Tor F1)
    gen3 = results["exp4_generalization_3class"]
    regimes = ["Random 5-Fold\nStratified CV", "Host-Disjoint\n(Src IP 5-Fold)", "Date-Disjoint\n(Campaign Tail)"]
    reg_keys = ["random_cv", "host_disjoint", "date_disjoint"]
    ft_keys = ["Full (64)", "No TCP Init Win (62)", "Size & Timing Core (33)"]
    ft_labels = ["Full (64 feats)", "No TCP Init Win (62 feats)", "Size & Timing Core (33 feats)"]
    ft_cols = ["#1e3a8a", "#059669", "#d97706"]

    xr = np.arange(len(regimes))
    for i, (fk, fl, fc) in enumerate(zip(ft_keys, ft_labels, ft_cols)):
        vals = [gen3[rk][fk]["macro_f1"]["mean"] for rk in reg_keys]
        errs = [gen3[rk][fk]["macro_f1"]["std"] for rk in reg_keys]
        bars = ax2.bar(xr + (i - 1) * w, vals, w, yerr=errs, capsize=3, label=fl, color=fc, edgecolor="black", lw=0.5)
        for b, v, e in zip(bars, vals, errs):
            ax2.text(b.get_x() + b.get_width() / 2, v + e + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax2.set_xticks(xr)
    ax2.set_xticklabels(regimes)
    ax2.set_ylim(0.0, 1.24)
    ax2.set_ylabel("3-Class Macro-F1")
    ax2.set_title("(b) Generalization Under Unseen Hosts & Capture Dates")
    ax2.legend(loc="upper right", frameon=True)
    sns.despine(ax=ax2)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_ablation_generalization.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # --- Figure 4: 5-Fold CV Model Comparison & 3-Class Confusion Matrix ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)

    exp1 = results["exp1_models_4class"]
    m_order = ["Majority (Dummy)", "Logistic Regression", "HistGradientBoosting", "Extra Trees", "Random Forest"]
    m_short = ["Dummy", "LogReg", "HistGB", "ExtraTrees", "RF (Ours)"]
    xm = np.arange(len(m_order))
    w = 0.25
    accs = [exp1[m]["acc"]["mean"] for m in m_order]
    acc_e = [exp1[m]["acc"]["std"] for m in m_order]
    mf1s = [exp1[m]["macro_f1"]["mean"] for m in m_order]
    mf1_e = [exp1[m]["macro_f1"]["std"] for m in m_order]
    tf1s = [exp1[m]["per_class"]["Tor"]["f1"]["mean"] for m in m_order]
    tf1_e = [exp1[m]["per_class"]["Tor"]["f1"]["std"] for m in m_order]

    b_a = ax1.bar(xm - w, accs, w, yerr=acc_e, capsize=2, label="Accuracy", color="#64748b")
    b_m = ax1.bar(xm, mf1s, w, yerr=mf1_e, capsize=2, label="Macro-F1", color="#2563eb")
    b_t = ax1.bar(xm + w, tf1s, w, yerr=tf1_e, capsize=2, label="Tor F1", color="#dc2626")
    for grp, err_arr in ((b_m, mf1_e), (b_t, tf1_e)):
        for bar, e in zip(grp, err_arr):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + e + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax1.set_xticks(xm)
    ax1.set_xticklabels(m_short)
    ax1.set_ylim(0, 1.13)
    ax1.set_ylabel("5-Fold Stratified CV Score")
    ax1.set_title("(a) Baselines vs. Ensembles (4-Class 5-Fold CV)")
    ax1.legend(loc="upper left", ncol=3, frameon=True)
    sns.despine(ax=ax1)

    cm3 = np.array(results["exp2_taxonomy"]["3-class RF"]["oof_summary"]["confusion_matrix"], dtype=float)
    cm3_pct = cm3 / cm3.sum(axis=1, keepdims=True) * 100.0
    annot = np.empty_like(cm3, dtype=object)
    for r in range(cm3.shape[0]):
        for c in range(cm3.shape[1]):
            annot[r, c] = f"{cm3_pct[r, c]:.2f}%\n({int(cm3[r, c]):,})"
    sns.heatmap(
        cm3_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=classes_3,
        yticklabels=classes_3,
        ax=ax2,
        cbar_kws={"label": "% of True Class"},
    )
    ax2.set_xlabel("Predicted Label")
    ax2.set_ylabel("True Label")
    ax2.set_title("(b) 3-Class Out-of-Fold Confusion Matrix (5-Fold CV)")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_models_confusion.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # --- Figure 5: Learning Curve & Selective Abstention / Calibration ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=300)

    lc = results["exp4_learning_curve"]
    fracs = [pt["fraction"] * 100 for pt in lc]
    tr_m = [pt["train_macro_f1_mean"] for pt in lc]
    tr_s = [pt["train_macro_f1_std"] for pt in lc]
    va_m = [pt["val_macro_f1_mean"] for pt in lc]
    va_s = [pt["val_macro_f1_std"] for pt in lc]
    ax1.errorbar(fracs, tr_m, yerr=tr_s, marker="o", capsize=3, label="Train Macro-F1", color="#059669", lw=2)
    ax1.errorbar(fracs, va_m, yerr=va_s, marker="s", capsize=3, label="5-Fold CV Macro-F1", color="#2563eb", lw=2)
    for f_pct, vm in zip(fracs, va_m):
        ax1.text(f_pct, vm - 0.008, f"{vm:.3f}", ha="center", va="top", fontsize=8, color="#1e40af")
    ax1.set_xlabel("Training Fold Size Used (%)")
    ax1.set_ylabel("Macro-F1 (3-Class RF)")
    ymin_lc = max(0.0, min(va_m) - 0.03)
    ax1.set_ylim(ymin_lc, 1.005)
    ax1.set_title("(a) Learning Curve: 3-Class Random Forest")
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(alpha=0.3, linestyle="--")
    sns.despine(ax=ax1)

    sweep = results["exp5_calibration"]["abstention_sweep"]
    taus = [row["threshold"] for row in sweep]
    covs = [row["coverage"] * 100 for row in sweep]
    sel_accs = [row["selective_acc"] * 100 for row in sweep]
    fp_red = [row["fp_reduction_pct"] for row in sweep]

    ax2.plot(taus, covs, marker="o", lw=2, color="#2563eb", label="Accepted Coverage (%)")
    ax2.plot(taus, sel_accs, marker="^", lw=2, color="#059669", label="Selective Accuracy (%)")
    ax2.plot(taus, fp_red, marker="s", lw=2, color="#dc2626", label="Regular->VPN/Tor FP Reduction (%)")
    ax2.axvline(0.85, color="#374151", linestyle="--", lw=1.2, label="Policy Gate tau=0.85")
    ax2.set_xlabel("Confidence Abstention Threshold (tau)")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 106)
    ax2.set_title("(b) Confidence Gating: Coverage vs. Error Suppression")
    ax2.legend(loc="lower right", fontsize=8, frameon=True)
    ax2.grid(alpha=0.3, linestyle="--")
    sns.despine(ax=ax2)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig5_learning_calibration.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # --- Figure 6: Importance Shift After Ablation & Exact Error-Propagation Case ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=300)

    perm_no_win = results["exp3_permutation_importance"]["No TCP Init Win (62)"][:10]
    p_feats = [it["feature"] for it in perm_no_win][::-1]
    p_vals = [it["mean"] for it in perm_no_win][::-1]
    ax1.barh(p_feats, p_vals, color="#0d9488", edgecolor="black", lw=0.5)
    ax1.set_xlabel("Permutation Macro-F1 Drop (Without Init Win)")
    ax1.set_title("(a) Top Compensating Features After Removing TCP Win")
    sns.despine(ax=ax1)

    case_fp = results["exp5_calibration"]["case_studies"]["fp_regular_as_tor"]
    pred_cls = case_fp["predicted_label"]
    # Plot top positive and negative exact tree-path contributions toward predicted class
    pos = case_fp["top_positive_drivers"][:4]
    neg = case_fp["top_negative_drivers"][:4]
    combined = [(it["feature"] + f" (={it['actual_value']:.0f})", it["tree_contrib"]) for it in pos + neg]
    combined.sort(key=lambda z: z[1])
    c_labels = [z[0] for z in combined]
    c_vals = [z[1] for z in combined]
    c_cols = ["#dc2626" if v > 0 else "#2563eb" for v in c_vals]
    ax2.barh(c_labels, c_vals, color=c_cols, edgecolor="black", lw=0.5)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_xlabel(f"Exact Tree-Path Contribution to P({pred_cls})")
    ax2.set_title(
        f"(b) Error Propagation: True Regular -> Misclassified {pred_cls} "
        f"(P={case_fp['max_prob']:.2f})"
    )
    sns.despine(ax=ax2)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig6_explainability_errorprop.png"), dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    t_start = time.time()

    print("Step 1/6: Loading and performing leakage-free forensics on Darknet.CSV...", flush=True)
    X, y4, y3, y_bin, src_ip, iso_dates, forensics = load_clean_dataset()
    tiers = build_feature_tiers(list(X.columns))
    classes_4 = sorted(y4.unique())
    classes_3 = sorted(y3.unique())
    classes_bin = sorted(y_bin.unique())

    skf4 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(X, y4))
    skf3 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(X, y3))
    skf_bin = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(X, y_bin))

    # --- Experiment 1: 5-Fold CV Model Comparison (4-Class & Seed Sensitivity) ---
    print("Step 2/6: Running Experiment 1 (5 models x 5-fold Stratified CV + 5-seed check)...", flush=True)
    models = {
        "Majority (Dummy)": Pipeline(
            [("imputer", SimpleImputer(strategy="median")), ("clf", DummyClassifier(strategy="most_frequent"))]
        ),
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=150, max_depth=12, class_weight="balanced", random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        "Extra Trees": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=100, max_depth=25, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        "Random Forest": make_rf_pipeline(),
    }

    exp1_4class: Dict[str, Any] = {}
    for m_name, m_pipe in models.items():
        print(f"  Evaluating {m_name} (4-class 5-fold CV)...", flush=True)
        if m_name == "Random Forest":
            res_m, oof_p4, oof_prob4 = evaluate_cv(m_pipe, X, y4, skf4, classes_4, collect_oof=True)
        else:
            res_m = evaluate_cv(m_pipe, X, y4, skf4, classes_4, collect_oof=False)
        exp1_4class[m_name] = res_m

    # 5-seed stability check on 80/20 split (3-class RF)
    seed_runs = []
    for seed in [0, 7, 21, 42, 99]:
        X_tr_s, X_te_s, y_tr_s, y_te_s = train_test_split(X, y3, test_size=0.20, random_state=seed, stratify=y3)
        rf_s = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=100, max_depth=25, random_state=seed, n_jobs=-1, class_weight="balanced"
                    ),
                ),
            ]
        )
        rf_s.fit(X_tr_s, y_tr_s)
        pr_s = rf_s.predict(X_te_s)
        tor_f1_s = float(precision_recall_fscore_support(y_te_s, pr_s, labels=["Tor"], zero_division=0)[2][0])
        seed_runs.append(
            {
                "seed": seed,
                "acc": float(accuracy_score(y_te_s, pr_s)),
                "macro_f1": float(f1_score(y_te_s, pr_s, average="macro")),
                "tor_f1": tor_f1_s,
            }
        )
    seed_summary = {
        "runs": seed_runs,
        "acc_mean": float(np.mean([r["acc"] for r in seed_runs])),
        "acc_std": float(np.std([r["acc"] for r in seed_runs], ddof=1)),
        "macro_f1_mean": float(np.mean([r["macro_f1"] for r in seed_runs])),
        "macro_f1_std": float(np.std([r["macro_f1"] for r in seed_runs], ddof=1)),
        "tor_f1_mean": float(np.mean([r["tor_f1"] for r in seed_runs])),
        "tor_f1_std": float(np.std([r["tor_f1"] for r in seed_runs], ddof=1)),
    }

    # --- Experiment 2: Label Taxonomy Reformulation (4-Class, 3-Class, Binary) ---
    print("Step 3/6: Running Experiment 2 (Label taxonomy reformulation: 4-class, 3-class, binary)...", flush=True)
    res_3class, oof_p3, oof_prob3 = evaluate_cv(make_rf_pipeline(), X, y3, skf3, classes_3, collect_oof=True)
    res_binary, _, _ = evaluate_cv(make_rf_pipeline(), X, y_bin, skf_bin, classes_bin, collect_oof=True)

    # 3-class linear baseline for direct comparison
    res_3class_lr = evaluate_cv(models["Logistic Regression"], X, y3, skf3, classes_3, collect_oof=False)
    res_3class_dummy = evaluate_cv(models["Majority (Dummy)"], X, y3, skf3, classes_3, collect_oof=False)

    exp2_taxonomy = {
        "4-class RF": exp1_4class["Random Forest"],
        "3-class RF": res_3class,
        "3-class LogReg": res_3class_lr,
        "3-class Dummy": res_3class_dummy,
        "Binary RF": res_binary,
    }

    # --- Experiment 3: Feature Ablations (4 Tiers x 4-class and 3-class) + Permutation Importance ---
    print("Step 4/6: Running Experiment 3 (TCP window & config ablations + permutation importance)...", flush=True)
    ablation_4: Dict[str, Any] = {"Full (64)": exp1_4class["Random Forest"]}
    ablation_3: Dict[str, Any] = {"Full (64)": res_3class}
    for t_name, t_cols in tiers.items():
        if t_name == "Full (64)":
            continue
        print(f"  Ablation tier {t_name} ({len(t_cols)} features)...", flush=True)
        ablation_4[t_name] = evaluate_cv(make_rf_pipeline(), X[t_cols], y4, skf4, classes_4, collect_oof=False)
        ablation_3[t_name] = evaluate_cv(make_rf_pipeline(), X[t_cols], y3, skf3, classes_3, collect_oof=False)

    # Permutation importance before and after removing TCP window features on fold 0
    tr0, te0 = skf3[0]
    perm_results = {}
    gini_results = {}
    for label_key, feat_cols in [("Full (64)", tiers["Full (64)"]), ("No TCP Init Win (62)", tiers["No TCP Init Win (62)"])]:
        pipe_p = make_rf_pipeline()
        pipe_p.fit(X[feat_cols].iloc[tr0], y3.iloc[tr0])
        imp_s = pd.Series(pipe_p.named_steps["clf"].feature_importances_, index=feat_cols).sort_values(ascending=False)
        gini_results[label_key] = [{"feature": f, "importance": float(v)} for f, v in imp_s.head(12).items()]
        p_imp = permutation_importance(
            pipe_p,
            X[feat_cols].iloc[te0],
            y3.iloc[te0],
            scoring="f1_macro",
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        p_df = (
            pd.DataFrame({"feature": feat_cols, "mean": p_imp.importances_mean, "std": p_imp.importances_std})
            .sort_values("mean", ascending=False)
        )
        perm_results[label_key] = [
            {"feature": r["feature"], "mean": float(r["mean"]), "std": float(r["std"])}
            for _, r in p_df.head(15).iterrows()
        ]

    # --- Experiment 4: Host-Disjoint & Date-Disjoint Generalization + Learning Curve + Hparam Sensitivity ---
    print("Step 5/6: Running Experiment 4 (Host-disjoint, Date-disjoint, learning curve, hyperparameter grid)...", flush=True)
    sgkf4 = list(StratifiedGroupKFold(n_splits=5).split(X, y4, src_ip))
    sgkf3 = list(StratifiedGroupKFold(n_splits=5).split(X, y3, src_ip))

    # Chronological campaign-tail date-disjoint split (0 overlapping dates between train & test)
    # VPN/NonVPN campaign runs Mar-Jun 2015 -> test >= 2015-05-25
    # Tor/Non-Tor campaign runs Apr 2015 - Feb 2016 -> test in 2016-02-24..2016-02-25
    test_date_set = {"2015-05-25", "2015-06-03", "2015-06-04", "2015-06-05", "2015-06-08", "2016-02-24", "2016-02-25"}
    is_test_date = iso_dates.isin(test_date_set).to_numpy()
    date_split = [(np.where(~is_test_date)[0], np.where(is_test_date)[0])]
    assert len(set(iso_dates[~is_test_date]) & set(iso_dates[is_test_date])) == 0

    date_split_counts = {
        "train": {k: int(v) for k, v in y3[~is_test_date].value_counts().items()},
        "test": {k: int(v) for k, v in y3[is_test_date].value_counts().items()},
        "test_dates": sorted(test_date_set),
        "train_dates_count": int(iso_dates[~is_test_date].nunique()),
        "test_dates_count": int(iso_dates[is_test_date].nunique()),
    }

    gen_tiers = ["Full (64)", "No TCP Init Win (62)", "Size & Timing Core (33)"]
    gen_3class = {
        "random_cv": {k: ablation_3[k] for k in gen_tiers},
        "host_disjoint": {},
        "date_disjoint": {},
        "date_split_counts": date_split_counts,
    }
    gen_4class = {"random_cv": {k: ablation_4[k] for k in gen_tiers}, "host_disjoint": {}}

    for tk in gen_tiers:
        cols_t = tiers[tk]
        print(f"  Generalization stress tests on {tk}...", flush=True)
        gen_3class["host_disjoint"][tk] = evaluate_cv(make_rf_pipeline(), X[cols_t], y3, sgkf3, classes_3)
        gen_3class["date_disjoint"][tk] = evaluate_cv(make_rf_pipeline(), X[cols_t], y3, date_split, classes_3)
        gen_4class["host_disjoint"][tk] = evaluate_cv(make_rf_pipeline(), X[cols_t], y4, sgkf4, classes_4)

    # Learning Curve (3-class RF, 5-fold CV)
    lc_points = []
    rng = np.random.RandomState(RANDOM_STATE)
    for frac in [0.10, 0.25, 0.50, 0.75, 1.00]:
        tr_scores, val_scores = [], []
        for tr_idx, te_idx in skf3:
            if frac < 1.0:
                sub_idx, _ = train_test_split(tr_idx, train_size=frac, stratify=y3.iloc[tr_idx], random_state=RANDOM_STATE)
            else:
                sub_idx = tr_idx
            est = make_rf_pipeline()
            est.fit(X.iloc[sub_idx], y3.iloc[sub_idx])
            tr_pred = est.predict(X.iloc[sub_idx])
            val_pred = est.predict(X.iloc[te_idx])
            tr_scores.append(f1_score(y3.iloc[sub_idx], tr_pred, average="macro"))
            val_scores.append(f1_score(y3.iloc[te_idx], val_pred, average="macro"))
        lc_points.append(
            {
                "fraction": frac,
                "train_macro_f1_mean": float(np.mean(tr_scores)),
                "train_macro_f1_std": float(np.std(tr_scores, ddof=1)),
                "val_macro_f1_mean": float(np.mean(val_scores)),
                "val_macro_f1_std": float(np.std(val_scores, ddof=1)),
            }
        )

    # Hyperparameter sensitivity (3-fold stratified CV on 3-class RF)
    skf3_3 = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE).split(X, y3))
    hparam_grid = []
    for n_est in [50, 100, 200]:
        for max_d in [10, 15, 25, None]:
            pipe_hp = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=n_est, max_depth=max_d, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
                        ),
                    ),
                ]
            )
            r_hp = evaluate_cv(pipe_hp, X, y3, skf3_3, classes_3)
            hparam_grid.append(
                {
                    "n_estimators": n_est,
                    "max_depth": "None" if max_d is None else max_d,
                    "acc_mean": r_hp["acc"]["mean"],
                    "macro_f1_mean": r_hp["macro_f1"]["mean"],
                    "tor_f1_mean": r_hp["per_class"]["Tor"]["f1"]["mean"],
                    "fit_s_mean": r_hp["fit_s"]["mean"],
                }
            )

    # --- Experiment 5: Confidence Calibration, Abstention & Error Propagation Audit ---
    print("Step 6/6: Running Experiment 5 (Calibration, abstention sweep & error-propagation case study)...", flush=True)
    y3_arr = y3.to_numpy()
    cal_metrics = compute_ece_and_brier(y3_arr, oof_prob3, classes_3, n_bins=10)

    max_p3 = np.max(oof_prob3, axis=1)
    sorted_p3 = np.sort(oof_prob3, axis=1)
    margins3 = sorted_p3[:, -1] - sorted_p3[:, -2]
    is_correct = oof_p3 == y3_arr
    is_fp_tunnel = (y3_arr == "Regular") & np.isin(oof_p3, ["Tor", "VPN"])

    conf_stats = {
        "correct_mean_prob": float(max_p3[is_correct].mean()),
        "correct_median_prob": float(np.median(max_p3[is_correct])),
        "correct_mean_margin": float(margins3[is_correct].mean()),
        "misclassified_count": int((~is_correct).sum()),
        "misclassified_mean_prob": float(max_p3[~is_correct].mean()),
        "misclassified_median_prob": float(np.median(max_p3[~is_correct])),
        "misclassified_mean_margin": float(margins3[~is_correct].mean()),
        "fp_regular_to_tunnel_count": int(is_fp_tunnel.sum()),
        "fp_regular_to_tunnel_mean_prob": float(max_p3[is_fp_tunnel].mean()),
        "fp_regular_to_tunnel_median_prob": float(np.median(max_p3[is_fp_tunnel])),
    }

    sweep_rows = []
    total_fp = int(is_fp_tunnel.sum())
    for tau in [0.50, 0.70, 0.80, 0.85, 0.90, 0.95]:
        accept = max_p3 >= tau
        cov = float(accept.mean())
        sel_acc = float(accuracy_score(y3_arr[accept], oof_p3[accept]))
        sel_f1 = float(f1_score(y3_arr[accept], oof_p3[accept], average="macro"))
        accepted_fp = int((is_fp_tunnel & accept).sum())
        fp_red_pct = float((1.0 - accepted_fp / max(1, total_fp)) * 100.0)
        sweep_rows.append(
            {
                "threshold": tau,
                "coverage": cov,
                "selective_acc": sel_acc,
                "selective_macro_f1": sel_f1,
                "remaining_fp": accepted_fp,
                "fp_reduction_pct": fp_red_pct,
            }
        )

    # Gate (P >= 0.85 AND margin >= 0.30)
    gate_accept = (max_p3 >= 0.85) & (margins3 >= 0.30)
    fp_tor_mask = (y3_arr == "Regular") & (oof_p3 == "Tor")
    fp_vpn_mask = (y3_arr == "Regular") & (oof_p3 == "VPN")
    fp_tor_total = int(fp_tor_mask.sum())
    fp_vpn_total = int(fp_vpn_mask.sum())
    fp_tor_caught = int((fp_tor_mask & (~gate_accept)).sum())
    fp_vpn_caught = int((fp_vpn_mask & (~gate_accept)).sum())

    gate_summary = {
        "conf_threshold": 0.85,
        "margin_threshold": 0.30,
        "coverage": float(gate_accept.mean()),
        "selective_acc": float(accuracy_score(y3_arr[gate_accept], oof_p3[gate_accept])),
        "selective_macro_f1": float(f1_score(y3_arr[gate_accept], oof_p3[gate_accept], average="macro")),
        "remaining_fp": int((is_fp_tunnel & gate_accept).sum()),
        "fp_reduction_pct": float((1.0 - (is_fp_tunnel & gate_accept).sum() / max(1, total_fp)) * 100.0),
        "fp_tor_total": fp_tor_total,
        "fp_tor_caught": fp_tor_caught,
        "fp_vpn_total": fp_vpn_total,
        "fp_vpn_caught": fp_vpn_caught,
    }

    # Case Studies on Fold 0 model
    tr_f0, te_f0 = skf3[0]
    pipe_case = make_rf_pipeline()
    pipe_case.fit(X.iloc[tr_f0], y3.iloc[tr_f0])
    X_te_imp = pipe_case.named_steps["imputer"].transform(X.iloc[te_f0])
    rf_case = pipe_case.named_steps["clf"]
    preds_case = rf_case.predict(X_te_imp)
    probs_case = rf_case.predict_proba(X_te_imp)
    y_te_case = y3.iloc[te_f0].to_numpy()
    te_indices = te_f0

    def extract_case(mask_arr: np.ndarray, pick_mode: str = "highest") -> Dict[str, Any]:
        cands = np.where(mask_arr)[0]
        if len(cands) == 0:
            return {}
        cand_probs = np.max(probs_case[cands], axis=1)
        if pick_mode == "highest":
            pos_in_te = cands[int(np.argmax(cand_probs))]
        elif pick_mode == "lowest":
            pos_in_te = cands[int(np.argmin(cand_probs))]
        else:
            pos_in_te = cands[0]
        global_row = int(te_indices[pos_in_te])
        base_p, contrib = exact_rf_tree_contributions(rf_case, X_te_imp[pos_in_te])
        max_diff = float(np.max(np.abs((base_p + contrib.sum(axis=0)) - probs_case[pos_in_te])))
        pred_lbl = str(preds_case[pos_in_te])
        pred_cls_i = list(rf_case.classes_).index(pred_lbl)

        # Rank feature contributions toward predicted class
        feat_vals = X_te_imp[pos_in_te]
        items = [
            (X.columns[j], float(contrib[j, pred_cls_i]), float(feat_vals[j]))
            for j in range(len(X.columns))
        ]
        items_pos = sorted([it for it in items if it[1] > 0], key=lambda z: -z[1])[:4]
        items_neg = sorted([it for it in items if it[1] < 0], key=lambda z: z[1])[:4]
        prob_map = {str(c): float(probs_case[pos_in_te, i]) for i, c in enumerate(rf_case.classes_)}
        out_case = format_naive_vs_calibrated(
            flow_id=global_row,
            true_label=str(y_te_case[pos_in_te]),
            pred_label=pred_lbl,
            prob_dict=prob_map,
            top_pos=items_pos,
            top_neg=items_neg,
        )
        out_case["decomposition_max_error"] = max_diff
        return out_case

    # Check if any Regular -> Tor flow falls below the gate (or pick lowest-conf Regular->Tor)
    sorted_case_p = np.sort(probs_case, axis=1)[:, ::-1]
    below_gate_case = (sorted_case_p[:, 0] < 0.85) | ((sorted_case_p[:, 0] - sorted_case_p[:, 1]) < 0.30)

    case_fp_tor = extract_case((y_te_case == "Regular") & (preds_case == "Tor"), pick_mode="lowest")
    case_fp_vpn_caught = extract_case((y_te_case == "Regular") & (preds_case == "VPN") & below_gate_case, pick_mode="lowest")
    if not case_fp_vpn_caught:
        case_fp_vpn_caught = extract_case((y_te_case == "Regular") & (preds_case == "VPN"), pick_mode="lowest")
    case_fp_vpn_high = extract_case((y_te_case == "Regular") & (preds_case == "VPN") & (~below_gate_case), pick_mode="highest")
    case_tp_tor = extract_case((y_te_case == "Tor") & (preds_case == "Tor"), pick_mode="highest")
    # Ensure fig6 has a valid FP case even if fp_regular_as_tor were empty
    if not case_fp_tor:
        case_fp_tor = case_fp_vpn_caught

    # Load earlier TreeSHAP summary from slides_assets/results.json if present for exact reference comparison
    prev_shap = {}
    prev_path = os.path.join(PROJECT_DIR, "slides_assets", "results.json")
    if os.path.exists(prev_path):
        prev_data = json.load(open(prev_path, encoding="utf-8"))
        prev_shap = prev_data.get("models", {}).get("_tor_shap_top", {})

    results = {
        "random_state": RANDOM_STATE,
        "forensics": forensics,
        "feature_tiers": {k: {"count": len(v), "features": v} for k, v in tiers.items()},
        "exp1_models_4class": exp1_4class,
        "exp1_seed_sensitivity_3class": seed_summary,
        "exp2_taxonomy": exp2_taxonomy,
        "exp3_ablation_4class": ablation_4,
        "exp3_ablation_3class": ablation_3,
        "exp3_gini_importance": gini_results,
        "exp3_permutation_importance": perm_results,
        "exp4_generalization_3class": gen_3class,
        "exp4_generalization_4class": gen_4class,
        "exp4_learning_curve": lc_points,
        "exp4_hparam_sensitivity": hparam_grid,
        "exp5_calibration": {
            "calibration_metrics": cal_metrics,
            "confidence_stats": conf_stats,
            "abstention_sweep": sweep_rows,
            "gate_summary": gate_summary,
            "case_studies": {
                "fp_regular_as_tor": case_fp_tor,
                "fp_regular_as_vpn_caught": case_fp_vpn_caught,
                "fp_regular_as_vpn_high": case_fp_vpn_high,
                "tp_tor": case_tp_tor,
            },
        },
        "previous_notebook_tor_shap_top": prev_shap,
        "total_runtime_seconds": float(time.time() - t_start),
    }

    json_path = os.path.join(OUT_DIR, "experiment_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results JSON to {json_path}", flush=True)

    print("Generating publication figures in report_assets/...", flush=True)
    make_figures(results, y3, oof_prob3, classes_3)
    print(f"All experiments and figures completed cleanly in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
