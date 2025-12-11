import numpy as np
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    precision_recall_curve,
    auc
)

def evaluate_model(model, X_test, y_test, threshold):
    scores = model.decision_function(X_test)
    preds = (scores >= threshold).astype(int)

    roc = roc_auc_score(y_test, scores)
    precision, recall, _ = precision_recall_curve(y_test, scores)
    pr_auc = auc(recall, precision)

    report = classification_report(y_test, preds, digits=4)

    return {
        "roc_auc": roc,
        "pr_auc": pr_auc,
        "report": report,
        "scores": scores
    }
