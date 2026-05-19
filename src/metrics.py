import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm


@torch.no_grad()
def collect_logits_and_features(model, loader, device, feature_layers=None):
    model.eval()
    logits_all, labels_all = [], []
    features = {name: [] for name in (feature_layers or [])}
    for x, y in tqdm(loader, desc="Collect model outputs"):
        x = x.to(device)
        logits, batch_features = model(x, return_features=True)
        logits_all.append(logits.cpu())
        labels_all.append(y.cpu())
        for name in features:
            features[name].append(batch_features[name].cpu())
    logits = torch.cat(logits_all).numpy()
    labels = torch.cat(labels_all).numpy()
    features = {k: torch.cat(v).numpy() for k, v in features.items()}
    return logits, labels, features


def softmax_np(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def accuracy_from_logits(logits, labels):
    return float((logits.argmax(axis=1) == labels).mean())


def confidence_from_logits(logits):
    return softmax_np(logits).max(axis=1)


def expected_calibration_error(logits, labels, n_bins=15):
    probs = softmax_np(logits)
    confidence = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidence > lo) & (confidence <= hi if i > 0 else confidence >= lo)
        prop = float(mask.mean())
        if mask.any():
            bin_acc = float(correct[mask].mean())
            bin_conf = float(confidence[mask].mean())
            ece += prop * abs(bin_acc - bin_conf)
        else:
            bin_acc, bin_conf = 0.0, 0.0
        rows.append(
            {
                "bin_lower": float(lo),
                "bin_upper": float(hi),
                "accuracy": bin_acc,
                "confidence": bin_conf,
                "count": int(mask.sum()),
            }
        )
    return float(ece), rows


def fpr_at_tpr(id_scores, ood_scores, target_tpr=0.95):
    id_scores = np.asarray(id_scores)
    ood_scores = np.asarray(ood_scores)
    threshold = float(np.quantile(id_scores, 1.0 - target_tpr))
    return float((ood_scores >= threshold).mean())


def ood_detection_metrics(id_scores, ood_scores):
    id_scores = np.asarray(id_scores)
    ood_scores = np.asarray(ood_scores)
    y_true = np.concatenate(
        [
            np.ones_like(id_scores, dtype=np.int64),
            np.zeros_like(ood_scores, dtype=np.int64),
        ]
    )
    scores = np.concatenate([id_scores, ood_scores])
    return {
        "ood_auroc": float(roc_auc_score(y_true, scores)),
        "ood_aupr": float(average_precision_score(y_true, scores)),
        "ood_fpr95": fpr_at_tpr(id_scores, ood_scores, target_tpr=0.95),
        "mean_id_confidence": float(id_scores.mean()),
        "mean_ood_confidence": float(ood_scores.mean()),
    }
