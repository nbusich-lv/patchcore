import os, re, json, csv
import numpy as np
import torch

# --- helper: extract timestamp ID from a path like ".../2025-04-25_11-20.jpg"
ID_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})")

def extract_id(path: str) -> str:
    m = ID_RE.search(str(path).replace("\\", "/"))
    return m.group(1) if m else os.path.splitext(os.path.basename(str(path)))[0]

def to_flat_scores(t):
    # Accepts torch.Tensor or numpy; flattens to 1D
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().numpy()
    return np.asarray(t).reshape(-1)

def best_threshold_by_f1(scores, y_true, n_steps=256):
    scores = np.asarray(scores, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=np.int64)

    # If scores constant, pick a trivial threshold
    if scores.max() == scores.min():
        thr = scores.max()
        preds = (scores > thr).astype(int)
        tp = (preds & y_true).sum()
        fp = (preds & (1 - y_true)).sum()
        fn = ((1 - preds) & y_true).sum()
        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        return thr, dict(precision=float(precision), recall=float(recall), f1=float(f1),
                        tp=int(tp), fp=int(fp), fn=int(fn), tn=int((1 - preds) & (1 - y_true).sum()))

    # Sweep thresholds on score range
    thrs = np.linspace(scores.min(), scores.max(), num=n_steps)
    best = (-1.0, thrs[0], 0,0,0,0)  # (f1, thr, tp, fp, fn, tn)
    for thr in thrs:
        preds = (scores > thr).astype(np.int64)
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fp = int(((preds == 1) & (y_true == 0)).sum())
        fn = int(((preds == 0) & (y_true == 1)).sum())
        tn = int(((preds == 0) & (y_true == 0)).sum())
        precision = tp / (tp + fp + 1e-9)
        recall    = tp / (tp + fn + 1e-9)
        f1        = 2 * precision * recall / (precision + recall + 1e-9)
        if f1 > best[0]:
            best = (f1, thr, tp, fp, fn, tn)

    f1, thr, tp, fp, fn, tn = best
    precision = tp / (tp + fp + 1e-9)
    recall    = tp / (tp + fn + 1e-9)
    return float(thr), dict(precision=float(precision), recall=float(recall), f1=float(f1),
                            tp=tp, fp=fp, fn=fn, tn=tn)

def evaluate_and_save(anomaly_list, test_paths, positive_ids_set, out_dir, patch_H=None, patch_W=None):
    """
    anomaly_list: list of tuples (anomaly_map, anomaly_scores) per test image
                - anomaly_scores can be [H,W] or [P] or [B,P]; we take max over patches
    test_paths:   list of file paths aligned with anomaly_list order
    positive_ids_set: set of image IDs (timestamps) that *should* have anomalies
    out_dir:      directory to save CSV/JSON
    """
    os.makedirs(out_dir, exist_ok=True)

    per_image = []  # rows: dict(id, path, score, y_true, pred@best_thr)
    scores = []
    y_true = []

    for i, (amap, ascores) in enumerate(anomaly_list):
        # flatten scores and take max as the image-level score
        if isinstance(ascores, torch.Tensor):
            # if [B,P] (B may be 1), squeeze batch then flatten
            a = ascores.detach().cpu().numpy()
        else:
            a = np.asarray(ascores)
        a = a.squeeze()
        score = float(to_flat_scores(a).max())
        img_path = test_paths[i]
        img_id = extract_id(img_path)
        is_pos = int(img_id in positive_ids_set)

        per_image.append({"idx": i, "id": img_id, "path": img_path, "score": score, "y_true": is_pos})
        scores.append(score)
        y_true.append(is_pos)

    # Tune threshold to maximize F1
    best_thr, metrics = best_threshold_by_f1(scores, y_true, n_steps=512)

    # Add predictions at best threshold
    for row in per_image:
        row["pred"] = int(row["score"] > best_thr)

    # Save CSV
    csv_path = os.path.join(out_dir, "anomaly_eval.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["idx","id","path","score","y_true","pred"])
        writer.writeheader()
        writer.writerows(per_image)

    # Save JSON summary
    summary = {
        "num_images": len(per_image),
        "num_positives": int(np.sum(y_true)),
        "best_threshold": best_thr,
        "metrics_at_best": metrics,
        "note": "score = max over patches in anomaly_scores; pred = score > best_threshold"
    }
    with open(os.path.join(out_dir, "anomaly_eval_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Print a quick report
    print(f"\nSaved per-image results to: {csv_path}")
    print("Best threshold (by F1):", best_thr)
    print("Metrics @ best thr:", summary["metrics_at_best"])

    return best_thr, summary, per_image