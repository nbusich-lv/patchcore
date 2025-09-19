# eval_grid.py
import os, re, csv, json, time
from pathlib import Path
from datetime import datetime

import numpy as np
import torch

# expects: from inference import infer
# expects: your test_loader, model, core_train_set ready

ID_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def extract_id(path: str) -> str:
    s = str(path).replace("\\", "/")
    m = ID_RE.search(s)
    return m.group(1) if m else os.path.splitext(os.path.basename(s))[0]


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def collect_test_paths(loader):
    paths = getattr(loader.dataset, "paths", None)
    if paths is not None:
        return list(paths)
    if hasattr(loader.dataset, "samples"):
        return [p for p, _ in loader.dataset.samples]
    if hasattr(loader.dataset, "imgs"):
        return [p for p, _ in loader.dataset.imgs]
    return [loader.dataset[i][0] for i in range(len(loader.dataset))]


def load_positive_ids(anom_folder: str | Path):
    folder = Path(anom_folder).expanduser().resolve()
    if not folder.exists():
        raise FileNotFoundError(f"Anomaly folder not found: {folder}")
    ids = set()
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            ids.add(extract_id(str(p)))
    return ids


def metrics_from_conf(tp, fp, fn, tn, eps=1e-9):
    precision = tp / (tp + fp + eps)
    recall    = tp / (tp + fn + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)
    acc       = (tp + tn) / (tp + tn + fp + fn + eps)
    specificity = tn / (tn + fp + eps)
    bal_acc   = 0.5 * (recall + specificity)
    return dict(
        tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
        precision=float(precision), recall=float(recall),
        f1=float(f1), accuracy=float(acc),
        specificity=float(specificity), balanced_accuracy=float(bal_acc)
    )


@torch.no_grad()
def _scores_and_labels(anomaly_list, test_paths, positive_ids):
    """Return image-level scores (max patch) and y_true (0/1)."""
    scores, y_true = [], []
    for i, (_, ascores) in enumerate(anomaly_list):
        a = to_numpy(ascores).reshape(-1)
        score = float(a.max())
        img_id = extract_id(test_paths[i])
        y = 1 if img_id in positive_ids else 0
        scores.append(score); y_true.append(y)
    return np.asarray(scores, float), np.asarray(y_true, int)


def _best_threshold(scores: np.ndarray, y_true: np.ndarray):
    """Sweep midpoints between unique scores and pick the best F1 (ties -> higher recall, fewer FP)."""
    uniq = np.unique(scores)
    if uniq.size == 1:
        # degenerate: all scores equal -> pick +/- inf edges so either all 0 or all 1
        edges = np.array([-np.inf, np.inf], dtype=float)
    else:
        edges = np.r_[-np.inf, (uniq[:-1] + uniq[1:]) / 2.0, np.inf]

    best = None
    for thr in edges:
        pred = (scores > thr).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())
        m = metrics_from_conf(tp, fp, fn, tn)
        rec = m["recall"]; f1 = m["f1"]; fps = m["fp"]

        if best is None:
            best = (thr, m)
        else:
            bf1 = best[1]["f1"]; brec = best[1]["recall"]; bfp = best[1]["fp"]
            # tie-break: higher recall, then fewer FP
            if (f1 > bf1) or (f1 == bf1 and (rec > brec or (rec == brec and fps < bfp))):
                best = (thr, m)
    return best  # (thr, metrics)


@torch.no_grad()
def grid_search_alpha_threshold(
    model,
    test_loader,
    core_train_set,
    anom_folder: str | Path,
    out_base_dir: str | Path,
    H: int,
    W: int,
    alpha_grid: list[float],
    topk: int = 1,
    radius: int = 1,
    device: str = "cuda",
    print_every: int = 5,
    save_every: int = 5,
):
    """
    Runs infer(...) once per alpha, then sweeps thresholds to maximize F1.
    Saves incremental CSV and a final best summary.

    Returns:
      best = dict(alpha=..., threshold=..., metrics=..., num_images=..., num_positives=..., out_dir=...)
    """
    from inference import infer  # local import to match your repo layout

    # Unique output dir for the grid run
    out_dir = Path(out_base_dir) / f"grid_alpha_thr_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "grid_results.csv"
    best_json = out_dir / "best_summary.json"

    # Ground-truth & paths
    positive_ids = load_positive_ids(anom_folder)
    test_paths = collect_test_paths(test_loader)

    # CSV header
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "alpha", "threshold",
                "f1","precision","recall","accuracy","specificity","balanced_accuracy",
                "tp","fp","fn","tn",
                "num_images","num_positives"
            ],
        )
        writer.writeheader()

    global_best = None
    total_done = 0
    t0 = time.time()

    for a_idx, alpha in enumerate(alpha_grid):
        # Run the model once for this alpha
        anomaly_list = infer(
            model, test_loader, core_train_set,
            H=H, W=W, topk=topk, radius=radius, alpha=alpha,
            threshold=0.0,  # threshold handled by sweep
            device=device
        )

        scores, y_true = _scores_and_labels(anomaly_list, test_paths, positive_ids)
        num_images = int(scores.shape[0])
        num_pos = int(y_true.sum())

        # Find best threshold for this alpha
        thr, mets = _best_threshold(scores, y_true)

        # Update global best
        rec = {
            "alpha": float(alpha),
            "threshold": float(thr),
            **{k: mets[k] for k in ["f1","precision","recall","accuracy","specificity","balanced_accuracy","tp","fp","fn","tn"]},
            "num_images": num_images,
            "num_positives": num_pos,
        }

        # Append to CSV
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rec.keys()))
            writer.writerow(rec)

        # Decide if this is the global best (tie-breaks: higher recall, then fewer FP)
        if global_best is None:
            global_best = rec
        else:
            gb, rb = global_best, rec
            if (rb["f1"] > gb["f1"]) or (
                rb["f1"] == gb["f1"] and (rb["recall"] > gb["recall"] or (rb["recall"] == gb["recall"] and rb["fp"] < gb["fp"]))
            ):
                global_best = rec

        total_done += 1

        # Periodic progress print/save
        if total_done % print_every == 0:
            dt = time.time() - t0
            print(f"[grid] tried {total_done} / {len(alpha_grid)} alphas in {dt:.1f}s | "
                  f"current best: alpha={global_best['alpha']:.4f} thr={global_best['threshold']:.4f} "
                  f"F1={global_best['f1']:.4f} Rec={global_best['recall']:.4f} FP={global_best['fp']}")

        if total_done % save_every == 0:
            with open(best_json, "w") as f:
                json.dump({"best": global_best, "updated_at": datetime.now().isoformat()}, f, indent=2)

    # Final save
    with open(best_json, "w") as f:
        json.dump(
            {
                "best": global_best,
                "updated_at": datetime.now().isoformat(),
                "out_dir": str(out_dir),
            },
            f, indent=2
        )

    print("\n=== Grid Search Complete ===")
    print(f"Output dir: {out_dir}")
    print(f"Best alpha={global_best['alpha']:.6f}  threshold={global_best['threshold']:.6f}")
    for k in ["f1","precision","recall","accuracy","specificity","balanced_accuracy"]:
        print(f"{k:>18}: {global_best[k]:.4f}")
    print("Counts    :", f"TP={global_best['tp']}  FP={global_best['fp']}  FN={global_best['fn']}  TN={global_best['tn']}")
    print(f"num_images={global_best['num_images']}  num_positives={global_best['num_positives']}")

    global_best["out_dir"] = str(out_dir)
    return global_best
