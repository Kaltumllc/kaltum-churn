import streamlit as st
import pandas as pd
import numpy as np
import joblib, json
import matplotlib.pyplot as plt

st.set_page_config(page_title="Kaltum Churn Predictor", page_icon="📱", layout="wide")

@st.cache_resource
def load():
    model    = joblib.load("models/best_model.pkl")
    scaler   = joblib.load("models/scaler.pkl")
    encoders = joblib.load("models/encoders.pkl")
    feats    = joblib.load("models/feature_names.pkl")
    with open("models/meta.json") as f: meta = json.load(f)
    df = pd.read_csv("data/churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return model, scaler, encoders, feats, meta, df

model, scaler, encoders, feats, meta, df = load()

st.sidebar.title("📱 Kaltum Churn Analytics")
page = st.sidebar.radio("Navigate", ["📊 Dashboard", "🔮 Predict", "📈 Model Comparison"])

if page == "📊 Dashboard":
    st.title("Customer Churn Analytics Dashboard")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("👥 Total Customers", f"{len(df):,}")
    c2.metric("🚪 Churned", f"{df.Churn.sum():,}")
    c3.metric("📉 Churn Rate", f"{df.Churn.mean():.1%}")
    c4.metric("🏆 Best Model", meta["best_model"])
    st.markdown("---")
    fig, axes = plt.subplots(1,3,figsize=(15,4),facecolor="#1e293b")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#94a3b8")
        for s in ax.spines.values(): s.set_edgecolor("#334155")
    tenure_stay = df[df.Churn==0]["tenure"]
    tenure_left = df[df.Churn==1]["tenure"]
    axes[0].hist(tenure_stay, bins=20, alpha=0.6, color="#34d399", label="Stayed")
    axes[0].hist(tenure_left, bins=20, alpha=0.6, color="#f87171", label="Churned")
    axes[0].set_title("Churn by Tenure", color="white")
    axes[0].set_xlabel("Months", color="#94a3b8")
    axes[0].legend(facecolor="#334155", labelcolor="white")
    contracts = df.groupby("Contract")["Churn"].mean()*100
    axes[1].bar(range(len(contracts)), contracts.values, color=["#f87171","#facc15","#34d399"])
    axes[1].set_title("Churn by Contract Type", color="white")
    axes[1].set_xticks(range(len(contracts)))
    axes[1].set_xticklabels(["Month-to-Month","One Year","Two Year"], color="white", fontsize=9)
    axes[1].set_ylabel("Churn Rate (%)", color="#94a3b8")
    charges_stay = df[df.Churn==0]["MonthlyCharges"]
    charges_left = df[df.Churn==1]["MonthlyCharges"]
    axes[2].hist(charges_stay, bins=20, alpha=0.6, color="#34d399", label="Stayed")
    axes[2].hist(charges_left, bins=20, alpha=0.6, color="#f87171", label="Churned")
    axes[2].set_title("Churn by Monthly Charges", color="white")
    axes[2].set_xlabel("Monthly Charges ($)", color="#94a3b8")
    axes[2].legend(facecolor="#334155", labelcolor="white")
    plt.tight_layout()
    st.pyplot(fig)

elif page == "🔮 Predict":
    st.title("🔮 Customer Churn Risk Predictor")
    st.caption(f"Model: **{meta['best_model']}** | ROC-AUC: **{meta['results'][meta['best_model']]['roc_auc']}**")
    c1,c2,c3 = st.columns(3)
    with c1:
        tenure       = st.slider("Tenure (months)", 0, 72, 12)
        monthly      = st.number_input("Monthly Charges ($)", 0.0, 120.0, 65.0)
        total        = st.number_input("Total Charges ($)", 0.0, 9000.0, 780.0)
        contract     = st.selectbox("Contract", ["Month-to-month","One year","Two year"])
    with c2:
        internet     = st.selectbox("Internet Service", ["DSL","Fiber optic","No"])
        payment      = st.selectbox("Payment Method", ["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])
        senior       = st.selectbox("Senior Citizen", ["No","Yes"])
        partner      = st.selectbox("Partner", ["Yes","No"])
    with c3:
        dependents   = st.selectbox("Dependents", ["No","Yes"])
        phone        = st.selectbox("Phone Service", ["Yes","No"])
        paperless    = st.selectbox("Paperless Billing", ["Yes","No"])
        techsupport  = st.selectbox("Tech Support", ["Yes","No","No internet service"])

    if st.button("⚡ Predict Churn Risk", use_container_width=True, type="primary"):
        defaults = {
            "gender":"Male","MultipleLines":"No","OnlineSecurity":"No",
            "OnlineBackup":"No","DeviceProtection":"No","StreamingTV":"No","StreamingMovies":"No"
        }
        provided = {
            "tenure":tenure,"MonthlyCharges":monthly,"TotalCharges":total,
            "Contract":contract,"InternetService":internet,"PaymentMethod":payment,
            "SeniorCitizen":1 if senior=="Yes" else 0,
            "Partner":partner,"Dependents":dependents,"PhoneService":phone,
            "PaperlessBilling":paperless,"TechSupport":techsupport,
        }
        row = {}
        for f in feats:
            if f in provided:
                val = provided[f]
                if f in encoders:
                    try: val = int(encoders[f].transform([str(val)])[0])
                    except: val = 0
                else: val = float(val)
            elif f in defaults:
                try: val = int(encoders[f].transform([defaults[f]])[0])
                except: val = 0
            else: val = 0
            row[f] = val
        X = pd.DataFrame([row])
        if meta["use_scaled"]:
            X = pd.DataFrame(scaler.transform(X), columns=feats)
        pred  = int(model.predict(X)[0])
        proba = float(model.predict_proba(X)[0][1])
        st.markdown("---")
        if pred == 1:
            st.error(f"⚠️ HIGH CHURN RISK — {proba*100:.1f}% probability of cancelling")
            st.warning("Actions: Offer loyalty discount, upgrade plan, assign retention specialist.")
        else:
            st.success(f"✅ LOW CHURN RISK — {proba*100:.1f}% probability of cancelling")
            st.info("Customer appears satisfied. Continue standard engagement.")
        st.progress(proba, text=f"Churn Probability: {proba*100:.1f}%")

elif page == "📈 Model Comparison":
    st.title("📈 Model Performance Comparison")
    rows = [{"Model":k,**v} for k,v in meta["results"].items()]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.subheader("Why ROC-AUC of 0.84 is strong")
    st.markdown("""
    - This dataset has **26.5% churn rate** — much more balanced than the attrition dataset
    - Logistic Regression wins again — clean linear relationships in telecom data
    - **0.84 ROC-AUC** means: 84% of the time the model correctly ranks a churner above a non-churner
    - In business terms: focus retention budget on top 20% flagged customers = catch 60%+ of churners
    """)
