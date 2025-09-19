import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
import shap
import matplotlib.pyplot as plt
import joblib
import os

st.set_page_config(page_title="AI Risk Assessment Dashboard", layout="wide")

# ----------------------------- Pre-load trained model -----------------------------
MODEL_FILE = "models/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX_rf_model.joblib"

@st.cache_resource
def load_trained_model(model_file=MODEL_FILE):
    if os.path.exists(model_file):
        try:
            model = joblib.load(model_file)
            return model
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None
    return None

trained_model = load_trained_model()

# ----------------------------- Utility functions -----------------------------
@st.cache_data
def load_csv(uploaded_file):
    return pd.read_csv(uploaded_file)

@st.cache_data
def basic_preprocess(df, label_col='label'):
    """Preprocessing: drop na, handle inf/NaN, remove constant cols, scale. Returns X, y, feature_names"""
    df = df.copy()

        # Clean column names (remove leading/trailing spaces)
    df.columns = df.columns.str.strip()
    
    if label_col in df.columns:
        df = df.dropna(subset=[label_col])
    numeric_df = df.select_dtypes(include=['int64', 'float64'])

    # Drop rows where label is missing
    if label_col in df.columns:
        df = df.dropna(subset=[label_col])

    # Only keep numeric columns
    numeric_df = df.select_dtypes(include=[np.number]).copy()

    # Separate features and labels
    if label_col in numeric_df.columns:
        y = numeric_df[label_col].astype(int)
        X = numeric_df.drop(columns=[label_col])
    else:
        y = None
        X = numeric_df

    # Replace inf/-inf with NaN and then fill missing with median
    if np.isinf(X.values).any():
        st.warning("⚠️ Infinite values detected. Replacing with NaN.")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())

    # Drop constant columns (same value everywhere)
    constant_cols = [col for col in X.columns if X[col].nunique() <= 1]
    if constant_cols:
        st.warning(f"⚠️ Dropping constant columns: {constant_cols}")
        X = X.drop(columns=constant_cols)

    # Scale features
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    return X_scaled, y, X.columns.tolist()

@st.cache_resource
def train_model(X, y, random_state=42):
    if y is None:
        return None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=200, random_state=random_state)
    calibrated = CalibratedClassifierCV(clf, cv=3)
    calibrated.fit(X_train, y_train)
    preds = calibrated.predict(X_test)
    probs = calibrated.predict_proba(X_test)[:, 1]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, preds, average='binary', zero_division=0
    )
    try:
        roc = roc_auc_score(y_test, probs)
    except Exception:
        roc = None
    metrics = {"precision": precision, "recall": recall, "f1": f1, "roc_auc": roc}
    return calibrated, metrics

def compute_risk_score(proba, asset_crit=1.0, rule_adj=0.0):
    raw = float(proba)
    score = int(round(100 * raw * asset_crit + rule_adj * 100))
    score = max(0, min(100, score))
    if score >= 80:
        level = "Critical"
    elif score >= 50:
        level = "High"
    elif score >= 20:
        level = "Medium"
    else:
        level = "Low"
    return score, level

# ----------------------------- Streamlit UI -----------------------------
st.title("AI-Powered Risk Assessment Dashboard — Prototype")

sidebar = st.sidebar
sidebar.header("Data & Model")
uploaded = sidebar.file_uploader("Upload flow/alert CSV (CICIDS-like)", type=['csv'])
label_col = sidebar.text_input("Label column (for supervised training)", value='label')
train_now = sidebar.checkbox("Train model on uploaded data", value=False)

# Persistent session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'metrics' not in st.session_state:
    st.session_state.metrics = None
if 'X_columns' not in st.session_state:
    st.session_state.X_columns = None

# Load and preprocess
if uploaded is not None:
    df = load_csv(uploaded)
    st.sidebar.write(f"Rows: {len(df):,}")
    X, y, feat_names = basic_preprocess(df, label_col=label_col)
    st.session_state.X_columns = feat_names

    if train_now and y is not None:
        with st.spinner("Training model — this may take a moment"):
            model, metrics = train_model(X, y)
            st.session_state.model = model
            st.session_state.metrics = metrics
            st.session_state.raw_X = X
            st.sidebar.success("Model trained and cached in session")
    elif trained_model is not None:
        st.session_state.model = trained_model
        st.session_state.raw_X = X
        st.sidebar.success("Using pre-trained model for predictions")
    elif st.session_state.model is not None:
        st.sidebar.write("Using existing session model")
else:
    st.info("Upload a CSV with numeric features. For quick demo, you can create a small synthetic CSV with a 'label' column.")

# Navigation
page = st.sidebar.selectbox("Page", ['Overview', 'Assets', 'Incidents', 'Alert Detail', 'What-If Simulator'])

# ----------------------------- Pages -----------------------------
if page == 'Overview':
    st.header("Overview")
    col1, col2 = st.columns([2, 1])
    if uploaded is not None:
        st.write("### Dataset sample")
        st.dataframe(df.head(10))
    else:
        st.write("Upload data to populate dashboard.")

    if st.session_state.model is not None:
        st.subheader("Model performance (hold-out)")
        m = st.session_state.metrics
        st.metric("Precision", f"{m['precision']:.2f}")
        st.metric("Recall", f"{m['recall']:.2f}")
        st.metric("F1", f"{m['f1']:.2f}")
        if m.get('roc_auc') is not None:
            st.metric("ROC AUC", f"{m['roc_auc']:.2f}")
    else:
        st.warning("No trained model in session. Train on uploaded data or load a saved model (code customization needed).")

    st.subheader("Risk summary (sample predictions)")
    if uploaded is not None and st.session_state.model is not None:
        # Predict on a small sample
        sample_X = st.session_state.raw_X.sample(min(100, len(st.session_state.raw_X)), random_state=7)
        probs = st.session_state.model.predict_proba(sample_X)[:, 1]
        scores = [compute_risk_score(p)[0] for p in probs]
        levels = [compute_risk_score(p)[1] for p in probs]
        summary = pd.DataFrame({'risk_score': scores, 'level': levels})
        st.write(summary['level'].value_counts())
        st.bar_chart(summary['risk_score'].value_counts(bins=10).sort_index())
    else:
        st.info("Train a model and upload data to see risk summaries.")

if page == 'Assets':
    st.header("Asset Inventory (inferred from dataset)")
    if uploaded is None:
        st.info("Upload data to populate assets list")
    else:
        # For this prototype, attempt to infer an 'src_ip' or 'dst_ip' column, otherwise list unique indices
        ip_cols = [c for c in df.columns if 'ip' in c.lower() or 'src' in c.lower() or 'dst' in c.lower()]
        if ip_cols:
            key_col = ip_cols[0]
            st.write(f"Using `{key_col}` as asset identifier")
            assets = df[key_col].value_counts().rename_axis('asset').reset_index(name='count')
            # For each asset, compute a naive risk score by averaging model proba for its flows
            if st.session_state.model is not None:
                # we need to align features — this simple prototype assumes numeric columns match
                try:
                    X_full = st.session_state.raw_X
                    probs = st.session_state.model.predict_proba(X_full)[:, 1]
                    assets['avg_risk'] = df.join(pd.Series(probs, name='proba'))[key_col].groupby(df[key_col]).apply(lambda s: df.loc[s.index].join(pd.Series(probs, name='proba'))['proba'].mean()).values
                    assets['score'] = assets['avg_risk'].apply(lambda p: compute_risk_score(p)[0])
                    assets['level'] = assets['avg_risk'].apply(lambda p: compute_risk_score(p)[1])
                except Exception as e:
                    st.error(f"Could not compute per-asset risk: {e}")
            st.dataframe(assets.head(200))
        else:
            st.write("No IP-like columns found; showing simple index-based assets")
            assets = pd.DataFrame({'asset': df.index.astype(str), 'count': 1})
            st.dataframe(assets.head(200))

if page == 'Incidents':
    st.header("Incidents / Alerts")
    if uploaded is None or st.session_state.model is None:
        st.info("Upload data and train a model to list incidents")
    else:
        # Generate alerts where predicted probability over threshold
        X_full = st.session_state.raw_X
        X_full.columns = X_full.columns.str.strip()
        expected_features = st.session_state.model.feature_names_in_
        X_full = X_full[expected_features]
        probs = st.session_state.model.predict_proba(X_full)[:, 1]
        df_alerts = df.copy()
        df_alerts['proba'] = probs
        df_alerts['risk_score'] = df_alerts['proba'].apply(lambda p: compute_risk_score(p)[0])
        df_alerts['level'] = df_alerts['proba'].apply(lambda p: compute_risk_score(p)[1])
        threshold = st.slider('Alert threshold (probability)', 0.0, 1.0, 0.5)
        alerts = df_alerts[df_alerts['proba'] >= threshold].copy()
        st.write(f"{len(alerts)} alerts with proba >= {threshold}")
        # Show table with sorting and filters
        st.dataframe(alerts.sort_values('proba', ascending=False).head(500))

if page == 'Alert Detail':
    st.header("Alert Detail & Explainability")
    st.info("Select an alert index and view model explanation (SHAP)")
    if uploaded is None or st.session_state.model is None:
        st.info("Upload data and train a model to use this view")
    else:
        # Prepare explainer
        X_full = st.session_state.raw_X
        idx = st.number_input('Row index (0-based) to inspect', min_value=0, max_value=len(X_full)-1, value=0)
        proba = st.session_state.model.predict_proba(X_full.iloc[[idx]])[0, 1]
        score, level = compute_risk_score(proba)
        st.metric("Risk score", f"{score}", delta=None)
        st.write(f"Probability of malicious/attack: {proba:.3f} → Level: {level}")
        # SHAP explanation
        try:
            x_alert = X_full.iloc[[idx]]
            explainer = shap.Explainer(st.session_state.model.predict_proba, X_full)
            shap_values = explainer(x_alert)
            # Handle binary and multi-class
            values_to_plot = shap_values.values
            if values_to_plot.ndim == 3:  # multi-class
                pred_class = np.argmax(st.session_state.model.predict_proba(x_alert), axis=1)[0]
                values_to_plot = values_to_plot[0, :, pred_class]
            else:   # binary
                values_to_plot = values_to_plot[0, :]    
                
                #Plot top 12 features
            st.write("### SHAP values (top features)")
            # Render bar plot
            fig, ax = plt.subplots(figsize=(8, 3))
            shap.plots.bar(shap_values[0], max_display=12, show=False)
            st.pyplot(fig)
        except Exception as e:
            st.warning(f"SHAP explanation not available: {e}")

if page == 'What-If Simulator':
    st.header("What-If Simulator")
    st.write("Simulate changing asset criticality or applying a patch to see how risk score changes for an alert.")
    if uploaded is None or st.session_state.model is None:
        st.info("Upload data and train a model to try the simulator")
    else:
        X_full = st.session_state.raw_X
        idx = st.number_input('Alert row index to simulate', min_value=0, max_value=len(X_full)-1, value=0)
        base_proba = st.session_state.model.predict_proba(X_full.iloc[[idx]])[0, 1]
        st.write(f"Base probability: {base_proba:.3f}")
        crit = st.slider('Asset criticality multiplier', 0.5, 2.0, 1.0)
        adj = st.slider('Rule adjustment (-0.5..+0.5)', -0.5, 0.5, 0.0)
        new_score, new_level = compute_risk_score(base_proba, asset_crit=crit, rule_adj=adj)
        st.metric("Simulated risk score", f"{new_score}", delta=None)
        st.write(f"Simulated level: {new_level}")

# ----------------------------- Footer / Export -----------------------------
st.sidebar.markdown("---")
if st.session_state.model is not None and uploaded is not None:
    if st.sidebar.button("Export top alerts CSV"):
        X_full = st.session_state.raw_X
        probs = st.session_state.model.predict_proba(X_full)[:, 1]
        df_export = df.copy()
        df_export['proba'] = probs
        df_export['risk_score'] = df_export['proba'].apply(lambda p: compute_risk_score(p)[0])
        csv = df_export.sort_values('proba', ascending=False).to_csv(index=False)
        st.sidebar.download_button('Download alerts CSV', data=csv, file_name='alerts_export.csv', mime='text/csv')
