import pandas as pd
import numpy as np
import joblib, json, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

df = pd.read_csv("data/churn.csv")
print(f"Loaded: {df.shape[0]} rows")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
df = df.drop("customerID", axis=1)
df["Churn"] = (df["Churn"] == "Yes").astype(int)
print(f"Churn rate: {df.Churn.mean():.1%}")
cat_cols = df.select_dtypes(include="object").columns.tolist()
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le
X = df.drop("Churn", axis=1)
y = df["Churn"]
feature_names = list(X.columns)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_names)
X_test_sc  = pd.DataFrame(scaler.transform(X_test), columns=feature_names)
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=200, scale_pos_weight=3, random_state=42, eval_metric="logloss", verbosity=0),
    "LightGBM": LGBMClassifier(n_estimators=200, class_weight="balanced", random_state=42, verbose=-1),
}
results = {}
trained = {}
best_score, best_name = 0, ""
print(f"\n{'Model':<25} {'Accuracy':>9} {'F1':>8} {'ROC-AUC':>9}")
print("=" * 55)
for name, model in models.items():
    sc = (name == "Logistic Regression")
    Xtr = X_train_sc if sc else X_train
    Xte = X_test_sc if sc else X_test
    model.fit(Xtr, y_train)
    yp = model.predict(Xte)
    ypr = model.predict_proba(Xte)[:, 1]
    acc = float(accuracy_score(y_test, yp))
    f1 = float(f1_score(y_test, yp))
    roc = float(roc_auc_score(y_test, ypr))
    results[name] = {"accuracy": round(acc,4), "f1": round(f1,4), "roc_auc": round(roc,4)}
    trained[name] = model
    print(f"{name:<25} {acc:>9.4f} {f1:>8.4f} {roc:>9.4f}")
    if roc > best_score:
        best_score, best_name = roc, name
print(f"\nBEST: {best_name} ({best_score:.4f})")
bm = trained[best_name]
fi_dict = {}
if hasattr(bm, "feature_importances_"):
    fi = sorted(zip(feature_names, bm.feature_importances_.tolist()), key=lambda x: -x[1])[:10]
    fi_dict = {k: round(float(v),6) for k,v in fi}
elif hasattr(bm, "coef_"):
    fi = sorted(zip(feature_names, [abs(float(c)) for c in bm.coef_[0]]), key=lambda x: -x[1])[:10]
    fi_dict = {k: round(v,6) for k,v in fi}
joblib.dump(trained[best_name], "models/best_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(encoders, "models/encoders.pkl")
joblib.dump(feature_names, "models/feature_names.pkl")
meta = {"best_model": best_name, "use_scaled": bool(best_name=="Logistic Regression"), "results": results, "feature_importance": fi_dict, "feature_names": feature_names, "target": "Churn", "project": "Customer Churn Prediction"}
with open("models/meta.json","w") as f:
    json.dump(meta, f, indent=2)
print("Saved to models/")
