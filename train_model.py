# train_model.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib

# Try XGBoost, else skip
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

# ----- Paths -----
DATA_PATH = "data/Telco-Customer-Churn.csv"
os.makedirs("results", exist_ok=True)

# ----- Load & basic clean -----
df = pd.read_csv(DATA_PATH)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

# Encode target
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Drop ID if present
if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])

# Feature/target split
X = df.drop(columns=["Churn"])
y = df["Churn"]

# Identify column types
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()

# Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", StandardScaler(), numeric_cols),
    ],
    remainder="drop",
)

# Candidate models (all inside pipelines with identical preprocessing)
models = {
    "Logistic Regression": Pipeline(steps=[
        ("prep", preprocessor),
        ("clf", LogisticRegression(max_iter=1000))
    ]),
    "Random Forest": Pipeline(steps=[
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(n_estimators=300, random_state=42))
    ])
}

if HAS_XGB:
    models["XGBoost"] = Pipeline(steps=[
        ("prep", preprocessor),
        ("clf", XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42
        ))
    ])

# Train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Fit & evaluate
scores = {}
best_name, best_auc, best_pipe = None, -1, None

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    scores[name] = auc
    if auc > best_auc:
        best_auc, best_name, best_pipe = auc, name, pipe

print("AUC scores:", scores)
print(f"Best model: {best_name} (AUC={best_auc:.3f})")

# Save pipeline
model_path = f"results/{best_name.replace(' ', '_')}_pipeline.pkl"
joblib.dump(best_pipe, model_path)
print(f"Saved pipeline to {model_path}")

# Summary KPI
summary = pd.DataFrame({
    "Total Customers": [len(df)],
    "Churned": [int(y.sum())],
    "Active": [int((y == 0).sum())],
    "Churn Rate (%)": [round(y.mean()*100, 2)]
})
summary.to_csv("results/summary.csv", index=False)
print(summary)

# Plot churn distribution
plt.figure(figsize=(5,4))
y.value_counts().sort_index().plot(kind="bar")
plt.xticks([0,1], ["No Churn","Churn"])
plt.title("Churn Distribution")
plt.tight_layout()
plt.savefig("results/churn_distribution.png")
plt.close()

# Confusion matrix of best model
from sklearn.metrics import confusion_matrix
y_pred = best_pipe.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["No Churn","Churn"])
disp.plot()
plt.title(f"Confusion Matrix - {best_name}")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png")
plt.close()
