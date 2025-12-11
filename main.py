import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

from load_preprocess import load_and_preprocess
from train_autoencoder import train_ae
from evaluate import evaluate_model
from plot_results import plot_score_distribution

DATA_PATH = "creditcard.csv"

# Load data
X, y = load_and_preprocess(DATA_PATH)

# Separate normal and fraud
X_normal = X[y == 0]
X_fraud = X[y == 1]

# Train/validation split on NORMAL data only
X_train, X_val = train_test_split(
    X_normal, test_size=0.3, random_state=42
)

# Fit scaler ONLY on training normal data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_fraud_scaled = scaler.transform(X_fraud)

#Test set = validation normals + all fraud
X_test = np.vstack([X_val_scaled, X_fraud_scaled])
y_test = np.hstack([
    np.zeros(len(X_val_scaled)),
    np.ones(len(X_fraud_scaled))
])

# Train model
model = train_ae(X_train_scaled)

# Threshold (99.5 percentile of training scores)
train_scores = model.decision_function(X_train_scaled)
threshold = np.percentile(train_scores, 99.5)

# Evaluate
results = evaluate_model(model, X_test, y_test, threshold)

print("ROC AUC:", results["roc_auc"])
print("PR AUC:", results["pr_auc"])
print(results["report"])

plot_score_distribution(results["scores"], y_test, threshold)

# Save artifacts
joblib.dump(model, "pyod_autoencoder.joblib")
joblib.dump(scaler, "scaler.joblib")
