import os
import time
import joblib
import pandas as pd
import numpy as np
import streamlit as st

# Configure page
st.set_page_config(
    page_title="Encrypted Traffic Classifier & SOC Analyst",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern cybersecurity SOC aesthetic
st.markdown("""
<style>
    .metric-card {
        background-color: #1a1c24;
        border-radius: 8px;
        padding: 15px;
        border-left: 4px solid #00d26a;
        margin-bottom: 10px;
    }
    .stAlert {
        border-radius: 8px;
    }
    .pred-badge {
        font-size: 1.4rem;
        font-weight: 700;
        padding: 8px 16px;
        border-radius: 6px;
        display: inline-block;
        margin: 8px 0;
    }
    .badge-vpn { background-color: #2563eb; color: white; }
    .badge-tor { background-color: #dc2626; color: white; }
    .badge-nonvpn { background-color: #059669; color: white; }
    .badge-nontor { background-color: #4b5563; color: white; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_bundle():
    bundle_path = os.path.join(os.path.dirname(__file__), "model_artifacts", "rf_model_bundle.joblib")
    if not os.path.exists(bundle_path):
        st.error(f"Model artifacts not found at {bundle_path}. Please build artifacts first.")
        st.stop()
    return joblib.load(bundle_path)

@st.cache_data
def load_samples():
    sample_path = os.path.join(os.path.dirname(__file__), "model_artifacts", "sample_flows.csv")
    if os.path.exists(sample_path):
        return pd.read_csv(sample_path)
    return None

bundle = load_bundle()
rf_model = bundle['model']
feature_names = bundle['feature_names']
medians = bundle['medians']
classes = bundle['classes']
sample_flows = load_samples()

# Calculate top overall features for intuitive editing
importances = pd.Series(rf_model.feature_importances_, index=feature_names).sort_values(ascending=False)
top_features = list(importances.head(12).index)

# Header
st.title("🛡️ Encrypted Traffic Visibility & Policy-Triage Classifier")
st.caption("SENG 5070 Applied ML Project | Flow-Level Encrypted Traffic Categorization with Confidence Gating & Multi-Tier LLM Fallback")
st.info(
    "**Scope Notice (Dual-Use Technology):** This system classifies transport-layer encapsulation (`Regular / Non-Tor / NonVPN`, `VPN`, `Tor`) "
    "from flow metadata without decrypting payloads. Identifying `VPN` or `Tor` traffic indicates protocol encapsulation, **not** malicious activity or compromise."
)

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ System & Model Config")
    st.markdown(f"**Loaded Model:** `Random Forest Classifier`")
    st.markdown(f"**Input Dimension:** `{len(feature_names)} features`")
    st.markdown(f"**Classes:** `{', '.join(classes)}`")
    st.markdown(f"**Validation Accuracy:** `98.44%`")
    
    st.divider()
    st.subheader("🔑 LLM Security Analysis API")
    gemini_key = st.text_input(
        "Gemini API Key (Optional)",
        type="password",
        value=os.environ.get("GEMINI_API_KEY", ""),
        help="Used to generate SOC incident explanations. If left blank, offline deterministic synthesis is used."
    )
    openai_key = st.text_input(
        "OpenAI API Key (Optional Fallback)",
        type="password",
        value=os.environ.get("OPENAI_API_KEY", ""),
        help="Secondary fallback if Gemini fails."
    )
    
    st.info("🔒 Zero-leakage: Keys are processed in-memory and never logged or stored.")

CONFIDENCE_THRESHOLD = 0.85
MARGIN_THRESHOLD = 0.30


def exact_rf_tree_contributions(model, x_row: np.ndarray):
    """Compute exact per-feature additive path contributions across all RF trees."""
    n_classes = len(model.classes_)
    n_feat = x_row.shape[0]
    total_base = np.zeros(n_classes, dtype=np.float64)
    total_contrib = np.zeros((n_feat, n_classes), dtype=np.float64)
    x_2d = x_row.reshape(1, -1)

    for est in model.estimators_:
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

    n_trees = len(model.estimators_)
    return total_base / n_trees, total_contrib / n_trees


# LLM Explanation Helper
def generate_llm_explanation(predicted_class, confidences, top_pushing, top_resisting, abstained, max_prob, margin, g_key, o_key):
    triage_status = (
        f"UNCERTAIN / ABSTAINED (Max Prob={max_prob:.1%}, Margin={margin:.1%} below P>={CONFIDENCE_THRESHOLD:.0%} / Margin>={MARGIN_THRESHOLD:.0%} gate)"
        if abstained
        else f"HIGH-CONFIDENCE CATEGORIZATION (Max Prob={max_prob:.1%}, Margin={margin:.1%})"
    )
    prompt = f"""You are a Senior Network Policy & Security Operations Analyst.
A flow-level encrypted traffic classifier produced the following triage record (traffic type only, NOT a malware detector):
- Triage Status: {triage_status}
- Predicted Encapsulation Category: {predicted_class}
- Class Probabilities: {confidences}
- Top Positive Local Tree-Path Drivers (pushing toward {predicted_class}):
"""
    for feat, contrib, val in top_pushing:
        prompt += f"  * {feat}: value={val:,.2f}, path_contrib=+{contrib:.4f}\n"
    prompt += f"- Top Resisting Drivers (pushing away from {predicted_class}):\n"
    for feat, contrib, val in top_resisting:
        prompt += f"  * {feat}: value={val:,.2f}, path_contrib={contrib:.4f}\n"

    prompt += """
Guidelines:
1. Note explicitly that VPN/Tor encapsulation is dual-use and does NOT prove malicious intent on its own.
2. Explain which transport features drove the prediction and acknowledge uncertainty if Triage Status is UNCERTAIN/ABSTAINED.
3. Recommend proportional, non-punitive verification steps (e.g., check acceptable-use authorization or inspect logs manually if abstained; do NOT recommend automatic host isolation solely from flow category).
Keep the response strictly factual and under 140 words."""

    # 1. Primary: Gemini 2.5 Flash / 2.0 Flash
    if g_key:
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=g_key)
            for model_id in ("gemini-2.5-flash", "gemini-2.0-flash"):
                try:
                    res = client.models.generate_content(
                        model=model_id,
                        contents=prompt,
                        config=types.GenerateContentConfig(max_output_tokens=250, temperature=0.2)
                    )
                    if res.text:
                        return f"Google Gemini ({model_id})", res.text.strip()
                except Exception:
                    continue
        except Exception:
            pass

    # 2. Secondary: OpenAI gpt-4o-mini
    if o_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=o_key)
            res = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=250,
                temperature=0.2
            )
            text = res.choices[0].message.content
            if text:
                return "OpenAI (gpt-4o-mini Fallback)", text.strip()
        except Exception:
            pass

    # 3. Deterministic Calibrated Policy-Neutral Synthesizer (Zero-cost offline fallback)
    pos_str = ", ".join(f"{f} (+{c:.3f})" for f, c, _ in top_pushing[:3]) or "none"
    if abstained:
        offline_text = (
            f"**TRIAGE STATUS — ABSTAIN / MANUAL REVIEW:** Predicted category `{predicted_class}` falls below the "
            f"calibrated confidence gate (P={max_prob:.1%}, Margin={margin:.1%}; gate P>={CONFIDENCE_THRESHOLD:.0%}, Margin>={MARGIN_THRESHOLD:.0%}).\n\n"
            f"**TRANSPORT EVIDENCE:** Leading path drivers ({pos_str}) suggest partial similarity to `{predicted_class}`, "
            "but substantial class overlap prevents reliable automated classification.\n\n"
            "**POLICY & ACTION:** Encapsulation labels indicate protocol behavior, not maliciousness. Suppress automated policy "
            "enforcement and perform manual packet/host verification before acting."
        )
    else:
        offline_text = (
            f"**TRIAGE STATUS — POLICY AUDIT:** Flow classified as `{predicted_class}` with high confidence "
            f"(P={max_prob:.1%}, Margin={margin:.1%}) driven primarily by local tree-path contributions from {pos_str}.\n\n"
            f"**INTERPRETATION:** Transport-layer encapsulation (`VPN`/`Tor`/`Regular`) reflects tunneling configuration rather than "
            "malicious intent, as privacy tools serve both legitimate and unauthorized workflows.\n\n"
            f"**PROPORTIONAL NEXT STEP:** Check whether `{predicted_class}` traffic is permitted for the source host under "
            "organizational network policy; escalate only if corroborated by endpoint or threat-intelligence telemetry."
        )
    return "Calibrated Rule-Based Explainer (Offline Fallback)", offline_text

# Prediction Tabs
tab1, tab2, tab3 = st.tabs(["🚀 Interactive Flow Inspector", "📂 Batch CSV Prediction", "📊 Model Insights & Feature Importance"])

# --- TAB 1: Interactive Inspector ---
with tab1:
    st.subheader("Single Flow Classification & SOC Analysis")
    st.markdown("Select a real test sample or manually adjust the transport-layer characteristics below.")

    col_sample, col_status = st.columns([2, 1])
    
    # Preset selection
    with col_sample:
        preset_names = [f"Sample #{i+1} (Actual: {row['Actual_Label']})" for i, row in sample_flows.iterrows()] if sample_flows is not None else []
        selected_preset = st.selectbox("Load Pre-captured Flow Sample:", ["(Custom Values)"] + preset_names)

    # Initialize feature vector with medians
    active_vector = medians.copy()
    actual_label_hint = None

    if selected_preset != "(Custom Values)" and sample_flows is not None:
        idx = int(selected_preset.split("#")[1].split(" ")[0]) - 1
        sample_row = sample_flows.iloc[idx]
        actual_label_hint = sample_row.get("Actual_Label", "Unknown")
        for col in feature_names:
            if col in sample_row:
                active_vector[col] = float(sample_row[col])

    with col_status:
        if actual_label_hint:
            st.info(f"**Ground Truth Label:** `{actual_label_hint}`")
        else:
            st.write("")

    st.markdown("#### Primary Transport Features (High Gini Influence)")
    input_cols = st.columns(3)
    
    user_inputs = {}
    for i, feat in enumerate(top_features):
        col_target = input_cols[i % 3]
        default_val = float(active_vector.get(feat, medians.get(feat, 0.0)))
        # Format sensible step
        step_val = 1.0 if default_val > 10 else 0.01
        with col_target:
            user_inputs[feat] = st.number_input(
                f"{feat}",
                value=float(default_val),
                step=float(step_val),
                format="%.2f",
                key=f"input_{feat}_{selected_preset}"
            )
            # Update vector with user override
            active_vector[feat] = user_inputs[feat]

    with st.expander("🛠️ View / Adjust Remaining 52 Features"):
        st.caption("These secondary features are pre-filled with dataset medians or the selected sample's values.")
        extra_cols = st.columns(4)
        for i, feat in enumerate([f for f in feature_names if f not in top_features]):
            col_target = extra_cols[i % 4]
            default_val = float(active_vector.get(feat, medians.get(feat, 0.0)))
            with col_target:
                active_vector[feat] = st.number_input(
                    feat,
                    value=float(default_val),
                    format="%.2f",
                    key=f"extra_{feat}_{selected_preset}"
                )

    st.markdown("---")
    if st.button("🔍 Run Encrypted Traffic Prediction", type="primary", use_container_width=True):
        # Prepare feature dataframe matching exact training columns
        X_eval = pd.DataFrame([active_vector[feature_names]])
        
        # Predict & compute confidence gate
        predicted_class = rf_model.predict(X_eval)[0]
        probs = rf_model.predict_proba(X_eval)[0]
        prob_dict = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        sorted_p = np.sort(probs)[::-1]
        max_p = float(sorted_p[0])
        prob_margin = float(sorted_p[0] - sorted_p[1])
        abstained = (max_p < CONFIDENCE_THRESHOLD) or (prob_margin < MARGIN_THRESHOLD)

        # Compute exact local tree-path contributions for this specific flow
        _, contrib_mat = exact_rf_tree_contributions(rf_model, X_eval.to_numpy(dtype=np.float64)[0])
        pred_idx = list(classes).index(predicted_class)
        local_items = [
            (feature_names[j], float(contrib_mat[j, pred_idx]), float(X_eval.iloc[0, j]))
            for j in range(len(feature_names))
        ]
        top_pushing = sorted([it for it in local_items if it[1] > 0], key=lambda z: -z[1])[:4]
        top_resisting = sorted([it for it in local_items if it[1] < 0], key=lambda z: z[1])[:4]
        
        # Results Display
        st.subheader("🎯 Classification & Confidence Gate Results")
        if abstained:
            st.warning(
                f"⚠️ **Uncertain Classification — Manual Verification Required** "
                f"(Max Prob = {max_p:.1%}, Top-2 Margin = {prob_margin:.1%}; requires P >= {CONFIDENCE_THRESHOLD:.0%} and Margin >= {MARGIN_THRESHOLD:.0%})."
            )
        res_col1, res_col2 = st.columns([1, 2])
        
        with res_col1:
            badge_class = "badge-vpn" if "VPN" in predicted_class and "Non" not in predicted_class else (
                "badge-tor" if predicted_class == "Tor" else "badge-nonvpn"
            )
            st.markdown(f"<div class='pred-badge {badge_class}'>Predicted: {predicted_class}</div>", unsafe_allow_html=True)
            st.metric("Confidence Score", f"{max_p * 100:.1f}%", delta=f"Margin: {prob_margin * 100:.1f}%")
            
            if actual_label_hint:
                if actual_label_hint == predicted_class:
                    st.success("✅ Prediction matches ground truth!")
                else:
                    st.warning(f"⚠️ Differs from Ground Truth (`{actual_label_hint}`)")

        with res_col2:
            st.markdown("**Class Probability Distribution:**")
            prob_df = pd.DataFrame({
                "Class": classes,
                "Probability": probs
            }).sort_values(by="Probability", ascending=False)
            st.bar_chart(prob_df.set_index("Class"), height=180)

        # Generate Calibrated Policy-Neutral Explanation
        st.subheader("🤖 Calibrated Policy-Triage Explanation (Per-Flow Attributions)")
        with st.spinner("Generating calibrated policy explanation..."):
            source_engine, explanation = generate_llm_explanation(
                predicted_class=predicted_class,
                confidences=prob_dict,
                top_pushing=top_pushing,
                top_resisting=top_resisting,
                abstained=abstained,
                max_prob=max_p,
                margin=prob_margin,
                g_key=gemini_key,
                o_key=openai_key
            )
            
            st.markdown(f"**Explainer Engine:** `{source_engine}`")
            if abstained:
                st.warning(explanation)
            else:
                st.info(explanation)

# --- TAB 2: Batch CSV Upload ---
with tab2:
    st.subheader("📂 Batch Traffic Flow Classification")
    st.markdown("Upload a network flow capture CSV (CICFlowMeter / Darknet format) to classify all flows in bulk.")
    
    uploaded_file = st.file_uploader("Upload Network Flows CSV", type=["csv"])
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"Loaded **{len(batch_df):,}** rows. Processing data preparation pipeline...")
            
            # Clean duplicate and leakage columns
            clean_batch = batch_df.copy()
            for col in bundle['dropped_metadata']:
                if col in clean_batch.columns:
                    clean_batch.drop(columns=[col], inplace=True)
            for col in bundle['constant_cols']:
                if col in clean_batch.columns:
                    clean_batch.drop(columns=[col], inplace=True)
            if "Label" in clean_batch.columns:
                actual_batch_labels = clean_batch["Label"]
                clean_batch.drop(columns=["Label"], inplace=True)
            else:
                actual_batch_labels = None
                
            clean_batch.replace([np.inf, -np.inf], np.nan, inplace=True)
            
            # Align features
            for col in feature_names:
                if col not in clean_batch.columns:
                    clean_batch[col] = medians[col]
            clean_batch = clean_batch[feature_names].fillna(medians)
            
            # Predict & apply confidence gate
            batch_preds = rf_model.predict(clean_batch)
            batch_probs = rf_model.predict_proba(clean_batch)
            sorted_bp = np.sort(batch_probs, axis=1)[:, ::-1]
            bp_max = sorted_bp[:, 0]
            bp_margin = sorted_bp[:, 0] - sorted_bp[:, 1]
            bp_abstain = (bp_max < CONFIDENCE_THRESHOLD) | (bp_margin < MARGIN_THRESHOLD)

            batch_df["Predicted_Label"] = batch_preds
            batch_df["Confidence"] = bp_max.round(4)
            batch_df["Margin"] = bp_margin.round(4)
            batch_df["Gate_Status"] = np.where(bp_abstain, "Uncertain (Manual Review)", "Accepted")

            n_abstain = int(bp_abstain.sum())
            st.success(
                f"Classified {len(batch_df):,} network flows "
                f"({len(batch_df) - n_abstain:,} accepted by confidence gate; {n_abstain:,} flagged for manual review)."
            )

            b_col1, b_col2 = st.columns([1, 2])
            with b_col1:
                st.markdown("**Predicted Category Breakdown:**")
                st.write(batch_df["Predicted_Label"].value_counts())
            with b_col2:
                st.bar_chart(batch_df["Predicted_Label"].value_counts())

            lead_cols = ["Predicted_Label", "Confidence", "Margin", "Gate_Status"]
            st.dataframe(batch_df[lead_cols + [c for c in batch_df.columns if c not in lead_cols]].head(50))
            
            # Download button
            csv_data = batch_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Classified Flows as CSV",
                data=csv_data,
                file_name="classified_traffic_flows.csv",
                mime="text/csv"
            )
        except Exception as e:
            st.error(f"Error processing uploaded CSV: {e}")

# --- TAB 3: Model Insights ---
with tab3:
    st.subheader("📊 Model Feature Importance & Performance")
    st.markdown("Random Forest Gini importance rankings for the top encrypted traffic discriminators.")
    
    col_feat1, col_feat2 = st.columns([2, 1])
    with col_feat1:
        top_plot_df = importances.head(15).reset_index()
        top_plot_df.columns = ["Feature", "Gini Importance"]
        st.bar_chart(top_plot_df.set_index("Feature"))
        
    with col_feat2:
        st.markdown("**Key Observations & Interpretability Caveats:**")
        st.markdown("""
        - **TCP Initial Window Sizes:** `Bwd Init Win Bytes` and `FWD Init Win Bytes` carry high split importance, though ablation analysis shows they partially reflect capture-host TCP/OS stack defaults in addition to tunnel handshakes.
        - **Inactivity Delays & Timing:** `Idle Max`, `Idle Min`, and `Idle Mean` remain primary discriminators even when TCP window attributes are ablated.
        - **Packet Length Distribution:** Helps distinguish fixed-cell padding behavior from general application payloads, though VPN and NonVPN traffic share substantial overlap.
        """)
        st.metric("Total Generalization Features", len(feature_names))
        st.metric("Model Ensemble Size", "100 Trees")

st.markdown("---")
st.caption("🔒 Encrypted Traffic Classification System | Antigravity AI Platform")
