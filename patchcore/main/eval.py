# eval.py
import os, re, json, csv
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from utils import show_anomaly_results


def save_eval_results(
    anom_folder: str | Path,
    test_loader,
    anomaly_list,
    threshold: float,
    out_base_dir: str | Path,
    im_size: int,
    patch_size: int = 16,
    max_crops_per_image: int = 16,     # limit FP crops saved per image (set None for all)
):
    """
    Evaluate at a fixed threshold and produce:
      1) 3x1 visuals (show_anomaly_results) for FP, FN, TP
      2) Printed metrics
      3) For FP only: save native-resolution crops of patches predicted anomalous
         (patch score > threshold). If none exceed, saves the top-1 patch.

    Returns:
      out_dir (Path)
    """
    # -------------------- helpers --------------------
    IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    ID_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})")  # adjust if needed

    def extract_id(path: str) -> str:
        s = str(path).replace("\\", "/")
        m = ID_RE.search(s)
        return m.group(1) if m else os.path.splitext(os.path.basename(s))[0]

    def to_numpy(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def to_flat_scores(x):
        return to_numpy(x).reshape(-1)

    def _metrics_from_conf(tp, fp, fn, tn, eps=1e-9):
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

    def _collect_test_paths(loader):
        paths = getattr(loader.dataset, "paths", None)
        if paths is not None:
            return list(paths)
        if hasattr(loader.dataset, "samples"):
            return [p for p, _ in loader.dataset.samples]
        if hasattr(loader.dataset, "imgs"):
            return [p for p, _ in loader.dataset.imgs]
        return [loader.dataset[i][0] for i in range(len(loader.dataset))]

    def _load_positive_ids(folder: str | Path):
        folder = Path(folder).expanduser().resolve()
        if not folder.exists():
            raise FileNotFoundError(f"Anomaly folder not found: {folder}")
        ids = set()
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                ids.add(extract_id(str(p)))
        return ids

    def _ensure_2d_map(arr, fallback_shape=None):
        """
        Return 2D H_p x W_p from 1D/2D arrays.
        If flat and square -> reshape to (s, s).
        If fallback_shape provided (H_p, W_p), use it.
        """
        a = to_numpy(arr).squeeze()
        if a.ndim == 2:
            return a
        if a.ndim == 1:
            L = a.size
            if fallback_shape is not None:
                H_p, W_p = fallback_shape
                if H_p * W_p == L:
                    return a.reshape(H_p, W_p)
            s = int(round(L ** 0.5))
            if s * s == L:
                return a.reshape(s, s)
        raise ValueError(f"Cannot infer 2D map shape from array with shape {a.shape}")

    def _grid_boxes_native(native_w, native_h, H_p, W_p):
        """
        Compute integer crop boxes for each patch on the native image size,
        partitioning the image into an H_p x W_p regular grid:
        returns list of (x0, y0, x1, y1) for patch indices in row-major order.
        """
        # Use floor/ceil to cover full extent and avoid gaps at the right/bottom edges.
        xs = [round(i * native_w / W_p) for i in range(W_p + 1)]
        ys = [round(i * native_h / H_p) for i in range(H_p + 1)]
        boxes = []
        for r in range(H_p):
            for c in range(W_p):
                x0, x1 = xs[c], xs[c + 1]
                y0, y1 = ys[r], ys[r + 1]
                # Clamp just in case
                x0 = max(0, min(native_w - 1, x0))
                x1 = max(1, min(native_w,     x1))
                y0 = max(0, min(native_h - 1, y0))
                y1 = max(1, min(native_h,     y1))
                boxes.append((x0, y0, x1, y1))
        return boxes

    # -------------------- gather inputs --------------------
    positive_ids = _load_positive_ids(anom_folder)
    test_paths = _collect_test_paths(test_loader)

    assert isinstance(anomaly_list, (list, tuple)), "anomaly_list must be a list/tuple"
    assert len(anomaly_list) == len(test_paths), (
        f"Mismatch: {len(anomaly_list)} anomaly entries vs {len(test_paths)} test paths"
    )

    # -------------------- compute image-level scores --------------------
    per_image, scores, y_true, extracted_ids = [], [], [], []
    for i, (_, ascores) in enumerate(anomaly_list):
        a = to_numpy(ascores).squeeze()
        score = float(to_flat_scores(a).max())  # image-level score = max patch score
        path = test_paths[i]
        img_id = extract_id(path)
        is_pos = int(img_id in positive_ids)

        per_image.append(dict(idx=i, id=img_id, path=path, score=score, y_true=is_pos))
        scores.append(score)
        y_true.append(is_pos)
        extracted_ids.append(img_id)

    scores = np.asarray(scores, dtype=float)
    y_true = np.asarray(y_true, dtype=int)

    # -------------------- unique output dir --------------------
    out_dir = Path(out_base_dir) / f"eval_thr={threshold:.4f}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------- predictions & metrics --------------------
    thr = float(threshold)
    preds = (scores > thr).astype(int)

    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    metrics = _metrics_from_conf(tp, fp, fn, tn)

    # attach preds
    for r, p in zip(per_image, preds.tolist()):
        r["pred"] = int(p)

    # save per-image CSV + JSON summary
    with open(out_dir / "per_image.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["idx","id","path","score","y_true","pred"])
        writer.writeheader()
        writer.writerows(per_image)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(
            dict(
                num_images=len(per_image),
                num_positives=int(y_true.sum()),
                threshold_used=thr,
                metrics=metrics,
            ),
            f, indent=2
        )

    # -------------------- visuals (3x1) + FP native-res crops --------------------
    vis_root = out_dir / "vis"
    fp_dir   = vis_root / "incorrect" / "FP"
    fn_dir   = vis_root / "incorrect" / "FN"
    tp_dir   = vis_root / "correct_anomaly"
    fp_crops = fp_dir / "crops_native"   # FP patch crops at native resolution
    for d in [fp_dir, fn_dir, tp_dir, fp_crops]:
        d.mkdir(parents=True, exist_ok=True)

    # path -> index (robust to abs/rel)
    idx_by_path = {os.path.abspath(p): i for i, p in enumerate(test_paths)}

    for row in per_image:
        path = row["path"]
        abs_path = os.path.abspath(path)
        idx = idx_by_path.get(abs_path, None)
        if idx is None:
            idx = idx_by_path.get(path, None)
        if idx is None:
            continue

        y_t   = int(row["y_true"])
        pred  = int(row["pred"])
        score = float(row["score"])
        ex_id = row["id"]

        amap, ascores = anomaly_list[idx]
        amap_np   = to_numpy(amap)
        ascore_np = to_numpy(ascores)

        # load original for the 3x1 visualization (resized)
        with Image.open(path) as _im:
            orig_for_vis = _im.convert("RGB").resize((im_size, im_size))
            orig_for_vis = np.array(orig_for_vis)

        # choose bucket & tag
        if pred != y_t:
            if pred == 1 and y_t == 0:
                out_dir_cur, tag = fp_dir, "FP"
            elif pred == 0 and y_t == 1:
                out_dir_cur, tag = fn_dir, "FN"
            else:
                continue
        else:
            if y_t == 1:
                out_dir_cur, tag = tp_dir, "TP"
            else:
                continue

        # --- save the classic 3x1 figure ---
        max_patch = float(np.asarray(ascore_np).reshape(-1).max())
        fig_name = f"{ex_id}__{tag}__thr={thr:.4f}__score={score:.4f}__maxpatch={max_patch:.4f}.png"
        fig_path = out_dir_cur / fig_name

        fig = plt.figure(figsize=(6, 6), dpi=150)
        show_anomaly_results(
            orig_for_vis,
            ascore_np,
            amap_np,
            patch_size=patch_size,
            title=f"{tag} | id={ex_id}"
        )
        plt.savefig(fig_path, bbox_inches="tight")
        plt.close(fig)

        # --- FP only: save native-resolution crops of predicted anomalous patches ---
        if tag == "FP":
            # load native img for exact crops
            with Image.open(path) as im_native:
                im_native = im_native.convert("RGB")
                W, H = im_native.size

                # Determine 2D score grid (H_p x W_p)
                try:
                    # try amap shape first (often already H_p x W_p)
                    if amap_np.ndim >= 2:
                        H_p, W_p = np.array(amap_np).squeeze().shape[-2:]
                        score_2d = _ensure_2d_map(ascore_np, fallback_shape=(H_p, W_p))
                    else:
                        score_2d = _ensure_2d_map(ascore_np, fallback_shape=None)
                        H_p, W_p = score_2d.shape
                except Exception:
                    # fallback to square from flat
                    score_2d = _ensure_2d_map(ascore_np, fallback_shape=None)
                    H_p, W_p = score_2d.shape

                # Select predicted patches: score > threshold
                mask = score_2d > thr
                coords = np.argwhere(mask)  # list of [r, c]

                if coords.size == 0:
                    # no patch exceeded thr -> take the top-1 patch
                    flat_idx = int(np.argmax(score_2d))
                    r, c = divmod(flat_idx, W_p)
                    coords = np.array([[r, c]])

                # Optionally limit how many crops we save per image
                if max_crops_per_image is not None and coords.shape[0] > max_crops_per_image:
                    # keep highest-scoring ones
                    flat_scores = score_2d[coords[:, 0], coords[:, 1]]
                    order = np.argsort(-flat_scores)[:max_crops_per_image]
                    coords = coords[order]

                # Compute crop boxes for each patch in native coords
                boxes = _grid_boxes_native(W, H, H_p, W_p)

                for r, c in coords:
                    box = boxes[r * W_p + c]  # (x0, y0, x1, y1)
                    crop = im_native.crop(box)
                    patch_score = float(score_2d[r, c])
                    crop_name = f"{ex_id}__FP__r{r:02d}_c{c:02d}__score={patch_score:.4f}.png"
                    crop.save(fp_crops / crop_name)

    # -------------------- console metrics only --------------------
    print("\n=== Evaluation ===")
    print(f"Output dir: {out_dir}")
    print(f"Threshold (used): {thr:.6f}")
    print("Counts    :", f"TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    for k in ["accuracy","precision","recall","specificity","balanced_accuracy","f1"]:
        print(f"{k:>18}: {metrics[k]:.4f}")
    print("Confusion matrix (rows=actual [0,1], cols=pred [0,1]):")
    print(np.array([[tn, fp], [fn, tp]], dtype=int))

    return out_dir
