import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)

st.set_page_config(
    page_title="4Ps Compliance Risk Monitoring",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- STYLE --------------------
st.markdown("""
<style>
.stApp { background: #eef3fa; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #082d55 0%, #124c7d 100%);
}
[data-testid="stSidebar"] * { color: #ffffff; }
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
h1, h2, h3 { color: #173b67; }
.metric-card {
    background: #ffffff; border-radius: 13px; padding: 15px 17px;
    min-height: 105px; box-shadow: 0 2px 9px rgba(20,50,90,.08);
    border-top: 4px solid #2678c8;
}
.metric-label { color: #52647a; font-size: 13px; font-weight: 600; }
.metric-value { color: #173b67; font-size: 29px; font-weight: 800; margin-top: 4px; }
.panel {
    background: #ffffff; border-radius: 13px; padding: 15px;
    box-shadow: 0 2px 9px rgba(20,50,90,.07); margin-bottom: 12px;
}
.small-note { color: #60758c; font-size: 12px; }
div[data-testid="stDataFrame"] { background: white; }
</style>
""", unsafe_allow_html=True)

REQUIRED_COLUMNS = [
    "HH_ID", "Barangay", "Household_Size", "Monthly_Income",
    "Non_Compliant_Months", "Compliance_Status", "Risk_Level"
]
RISK_ORDER = ["Low", "Medium", "High"]
RISK_COLORS = {"Low": "#2694e8", "Medium": "#f3ad2e", "High": "#df4b4b"}

@st.cache_data
def load_default_data():
    return pd.read_csv("4ps_households.csv")

def validate_data(data):
    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        st.error("Missing required CSV columns: " + ", ".join(missing))
        st.stop()
    data = data.copy()
    for col in ["Household_Size", "Monthly_Income", "Non_Compliant_Months"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["HH_ID", "Barangay", "Risk_Level"])
    data["Risk_Level"] = data["Risk_Level"].astype(str).str.title()
    data = data[data["Risk_Level"].isin(RISK_ORDER)]
    return data

# -------------------- SIDEBAR --------------------
st.sidebar.markdown("## 🏠 4Ps MONITORING")
st.sidebar.caption("VERUELA, AGUSAN DEL SUR")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Household Profiles", "Risk Classification", "Model Performance", "About"]
)
st.sidebar.markdown("---")
st.sidebar.markdown("### Dataset")
uploaded = st.sidebar.file_uploader("Upload updated household CSV", type=["csv"])
try:
    raw = pd.read_csv(uploaded) if uploaded is not None else load_default_data()
except FileNotFoundError:
    st.error("The file 4ps_households.csv is missing. Put it in the same GitHub folder as app.py.")
    st.stop()
except Exception as e:
    st.error(f"Could not read CSV: {e}")
    st.stop()

data = validate_data(raw)
st.sidebar.caption(f"Loaded records: {len(data):,}")

st.sidebar.markdown("### Filters")
barangay_options = ["All Barangays"] + sorted(data["Barangay"].dropna().unique().tolist())
selected_barangay = st.sidebar.selectbox("Barangay", barangay_options)
risk_options = ["All Risk Levels"] + [r for r in RISK_ORDER if r in data["Risk_Level"].unique()]
selected_risk = st.sidebar.selectbox("Risk level", risk_options)

filtered = data.copy()
if selected_barangay != "All Barangays":
    filtered = filtered[filtered["Barangay"] == selected_barangay]
if selected_risk != "All Risk Levels":
    filtered = filtered[filtered["Risk_Level"] == selected_risk]

# -------------------- HEADER --------------------
st.markdown("""
# 🏠 4Ps Compliance Risk Monitoring
**Veruela, Agusan del Sur** · Household monitoring and decision-support dashboard
""")
st.markdown(
    '<p class="small-note">Use the sidebar to navigate, filter by barangay or risk level, '
    'and upload an updated CSV dataset.</p>', unsafe_allow_html=True
)

# -------------------- DASHBOARD --------------------
if page == "Dashboard":
    total = len(filtered)
    counts = filtered["Risk_Level"].value_counts()
    low, medium, high = [int(counts.get(r, 0)) for r in RISK_ORDER]

    cols = st.columns(4)
    metrics = [
        ("👥 TOTAL HOUSEHOLDS", total, "#2678c8"),
        ("🛡️ LOW RISK", low, "#28a568"),
        ("⚠️ MEDIUM RISK", medium, "#f0a322"),
        ("🚨 HIGH RISK", high, "#d94b4b")
    ]
    for col, (label, value, color) in zip(cols, metrics):
        with col:
            st.markdown(
                f'<div class="metric-card" style="border-top-color:{color}">'
                f'<div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value:,}</div></div>',
                unsafe_allow_html=True
            )

    st.write("")
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("📊 Household Risk Distribution")
        risk_df = (filtered["Risk_Level"].value_counts()
                   .reindex(RISK_ORDER, fill_value=0)
                   .rename_axis("Risk Level").reset_index(name="Households"))
        fig = px.pie(
            risk_df, names="Risk Level", values="Households", hole=.48,
            color="Risk Level", color_discrete_map=RISK_COLORS
        )
        fig.update_traces(textposition="inside", textinfo="percent+value")
        fig.update_layout(height=330, margin=dict(t=10, b=5, l=5, r=5),
                          legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("👨‍👩‍👧 Household Size Distribution")
        size_df = (filtered["Household_Size"].value_counts()
                   .sort_index().rename_axis("Household Size")
                   .reset_index(name="Households"))
        fig = px.bar(size_df, x="Household Size", y="Households",
                     text="Households", color="Households",
                     color_continuous_scale="Blues")
        fig.update_layout(height=330, margin=dict(t=10, b=5, l=5, r=5),
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("💰 Monthly Income Distribution")
        fig = px.histogram(filtered, x="Monthly_Income", nbins=12,
                           color_discrete_sequence=["#29a66d"])
        fig.update_layout(height=310, margin=dict(t=10, b=5, l=5, r=5),
                          xaxis_title="Monthly income (₱)", yaxis_title="Households")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("🏘️ Barangay Summary")
        brgy_df = (filtered.groupby("Barangay").size()
                   .reset_index(name="Households").sort_values("Households"))
        fig = px.bar(brgy_df, x="Households", y="Barangay", orientation="h",
                     text="Households", color="Households",
                     color_continuous_scale="Purples")
        fig.update_layout(height=310, margin=dict(t=10, b=5, l=5, r=5),
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.subheader("📋 Household Monitoring Records")
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download filtered household records",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_4ps_households.csv",
        mime="text/csv"
    )

# -------------------- HOUSEHOLD PROFILES --------------------
elif page == "Household Profiles":
    st.subheader("👥 Household Profiles")
    st.write(f"Showing **{len(filtered):,}** household records.")
    search_id = st.text_input("Search Household ID")
    profile_data = filtered
    if search_id.strip():
        profile_data = profile_data[
            profile_data["HH_ID"].astype(str).str.contains(search_id.strip(), case=False)
        ]
    st.dataframe(profile_data, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download profiles",
        profile_data.to_csv(index=False).encode("utf-8"),
        "household_profiles.csv", "text/csv"
    )

# -------------------- RISK CLASSIFICATION --------------------
elif page == "Risk Classification":
    st.subheader("⚠️ Household Risk Classification")
    st.caption("Risk groups below are read from the Risk_Level column in the uploaded dataset.")
    for level in RISK_ORDER:
        subset = filtered[filtered["Risk_Level"] == level]
        with st.expander(f"{level} Risk · {len(subset):,} households", expanded=(level == "High")):
            st.dataframe(subset, use_container_width=True, hide_index=True)
            if not subset.empty:
                st.download_button(
                    f"Download {level} Risk records",
                    subset.to_csv(index=False).encode("utf-8"),
                    f"{level.lower()}_risk_households.csv",
                    "text/csv",
                    key=f"download_{level}"
                )

# -------------------- MODEL PERFORMANCE --------------------
elif page == "Model Performance":
    st.subheader("📈 Random Forest Model Performance")
    st.warning(
        "Demonstration only: this sample CSV contains synthetic records and illustrative risk labels. "
        "Do not report these metrics as actual 4Ps program results."
    )
    features = ["Household_Size", "Monthly_Income", "Non_Compliant_Months"]
    model_data = data.dropna(subset=features + ["Risk_Level"]).copy()
    if model_data["Risk_Level"].nunique() < 2 or len(model_data) < 10:
        st.info("At least 10 records and two risk classes are needed to train the demonstration model.")
    else:
        X = model_data[features]
        y = model_data["Risk_Level"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        model = RandomForestClassifier(
            n_estimators=150, random_state=42, class_weight="balanced"
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, average="weighted", zero_division=0)
        recall = recall_score(y_test, predictions, average="weighted", zero_division=0)
        f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)

        metric_cols = st.columns(4)
        for col, label, value in zip(
            metric_cols, ["Accuracy", "Precision", "Recall", "F1-score"],
            [accuracy, precision, recall, f1]
        ):
            col.metric(label, f"{value * 100:.1f}%")

        left, right = st.columns(2)
        with left:
            st.markdown("#### Confusion Matrix")
            labels = [r for r in RISK_ORDER if r in y.unique()]
            cm = confusion_matrix(y_test, predictions, labels=labels)
            fig = px.imshow(cm, x=labels, y=labels, text_auto=True,
                            color_continuous_scale="Blues",
                            labels=dict(x="Predicted", y="Actual", color="Count"))
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.markdown("#### Feature Importance")
            importance = pd.DataFrame({
                "Feature": features,
                "Importance": model.feature_importances_
            }).sort_values("Importance")
            fig = px.bar(importance, x="Importance", y="Feature",
                         orientation="h", text_auto=".2f",
                         color="Importance", color_continuous_scale="Teal")
            fig.update_layout(height=350, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

        st.caption(
            f"Evaluation used a stratified 75/25 train-test split "
            f"({len(X_train)} training records, {len(X_test)} test records)."
        )

# -------------------- ABOUT --------------------
elif page == "About":
    st.subheader("ℹ️ About the System")
    st.write(
        "The 4Ps Compliance Risk Monitoring Dashboard is a prototype decision-support "
        "interface for viewing household profiles, compliance indicators, and risk groups "
        "in selected barangays of Veruela, Agusan del Sur."
    )
    st.info(
        "The included CSV is synthetic sample data created only to demonstrate the dashboard. "
        "Replace it with authorized, anonymized, and verified records before using it for research "
        "or presenting real program findings."
    )
    st.markdown("**Dataset fields**")
    st.dataframe(pd.DataFrame({
        "Column": REQUIRED_COLUMNS,
        "Description": [
            "Unique sample household code", "Barangay name", "Number of household members",
            "Monthly household income in Philippine pesos", "Number of non-compliant months",
            "Compliance status category", "Sample risk category"
        ]
    }), use_container_width=True, hide_index=True)

st.sidebar.markdown("---")
st.sidebar.caption("Prototype dashboard · Use authorized and anonymized data")
