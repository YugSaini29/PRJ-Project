import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from typing import Dict, Any, Union
import torch

def compute_classification_metrics(
    y_true: Union[np.ndarray, torch.Tensor],
    y_pred_probs: Union[np.ndarray, torch.Tensor],
    threshold: float = 0.5,
    task_type: str = "binary"
) -> Dict[str, Any]:
    """
    Computes performance metrics specifically oriented for surveillance altercation detection:
    Accuracy, Precision, Recall, F1-Score, False Positive Rate (FPR), False Negative Rate (FNR),
    and Confusion Matrix.
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred_probs, torch.Tensor):
        y_pred_probs = y_pred_probs.detach().cpu().numpy()

    if task_type == "binary":
        # y_pred_probs can be shape (N,) or (N, 2)
        if y_pred_probs.ndim == 2 and y_pred_probs.shape[1] == 2:
            fight_probs = y_pred_probs[:, 1]
        else:
            fight_probs = y_pred_probs.ravel()

        y_pred = (fight_probs >= threshold).astype(int)

        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        try:
            auc = roc_auc_score(y_true, fight_probs)
        except Exception:
            auc = 0.5

        return {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(auc), 4),
            "false_positive_rate": round(float(fpr), 4),
            "false_negative_rate": round(float(fnr), 4),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
            "threshold": threshold
        }
    else:
        # Multiclass evaluation
        y_pred = np.argmax(y_pred_probs, axis=1)
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_true, y_pred)

        return {
            "accuracy": round(float(acc), 4),
            "precision_weighted": round(float(prec), 4),
            "recall_weighted": round(float(rec), 4),
            "f1_weighted": round(float(f1), 4),
            "confusion_matrix": cm.tolist()
        }

def format_metrics_summary(metrics: Dict[str, Any]) -> str:
    lines = [
        "----------------------------------------",
        " Surveillance Altercation Detection Metrics",
        "----------------------------------------",
        f" Accuracy:            {metrics.get('accuracy', 0.0):.2%}",
        f" Precision:           {metrics.get('precision', 0.0):.2%}",
        f" Recall:              {metrics.get('recall', 0.0):.2%}",
        f" F1-Score:            {metrics.get('f1_score', 0.0):.4f}",
        f" ROC-AUC:             {metrics.get('roc_auc', 0.0):.4f}",
        f" False Positive Rate: {metrics.get('false_positive_rate', 0.0):.2%}",
        f" False Negative Rate: {metrics.get('false_negative_rate', 0.0):.2%}",
        "----------------------------------------",
        f" Confusion Matrix (TP={metrics.get('true_positives')}, FP={metrics.get('false_positives')}, TN={metrics.get('true_negatives')}, FN={metrics.get('false_negatives')})",
        "----------------------------------------"
    ]
    return "\n".join(lines)
