from torchvision import transforms
from PIL import Image, ImageFile
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import torch
import warnings

ImageFile.LOAD_TRUNCATED_IMAGES = True  # tolerate truncated JPEGs

def load_image(path: str | Path):
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except Exception as e:
        warnings.warn(f"[load_image] Skipping bad file {path}: {e}")
        return None

def _is_valid_image(p: Path) -> bool:
    try:
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            im.load()
        return True
    except Exception:
        return False

class ImageOnlyDataset(Dataset):
    def __init__(self, root, transform=None, recursive=True,
                 exts=(".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"),
                 prefilter_bad=True):
        self.root = Path(root)
        self.transform = transform
        it = self.root.rglob("*") if recursive else self.root.glob("*")
        paths = [p for p in it if p.suffix.lower() in exts and p.is_file()]
        if prefilter_bad:
            good = []
            for p in paths:
                if _is_valid_image(p):
                    good.append(p)
                else:
                    warnings.warn(f"[dataset] Removing bad file: {p}")
            paths = good
        self.paths = sorted(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = load_image(path)
        if img is None:
            # If prefilter_bad=False, we might still encounter a bad file at runtime.
            # Return a black image of a safe size only if you *must* keep length constant.
            # Safer: raise and let DataLoader retry another sample.
            raise RuntimeError(f"Bad image encountered at runtime: {path}")
        if self.transform:
            img = self.transform(img)
        return img  # <-- always a single tensor

def make_transform(resize_size: int = 640):
    to_tensor = transforms.ToTensor()
    resize = transforms.Resize((resize_size, resize_size), antialias=True)
    normalize = transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    return transforms.Compose([to_tensor, resize, normalize])

# allow truncated JPEGs instead of crashing

def show_anomaly_results(original_img, anomaly_scores, anomaly_map, patch_size, title="Anomaly Visualization"):
    """
    original_img: [H, W, 3] numpy image
    anomaly_scores: [P,] array of distances
    anomaly_map: [P,] binary mask
    patch_size: int, patch size used during feature extraction
    """

    H, W, _ = original_img.shape
    H_p, W_p = H // patch_size, W // patch_size

    # Reshape patch-level vectors into 2D maps
    score_map = anomaly_scores.reshape(H_p, W_p)
    map_bin = anomaly_map.reshape(H_p, W_p)

    plt.figure(figsize=(12, 4))
    
    # Original image
    plt.subplot(1, 3, 1)
    plt.imshow(original_img)
    plt.title("Original Image")
    plt.axis("off")

    # Raw anomaly scores
    plt.subplot(1, 3, 2)
    plt.imshow(score_map, cmap="jet")
    plt.colorbar()
    plt.title("Anomaly Scores")

    # Binary anomaly mask
    plt.subplot(1, 3, 3)
    plt.imshow(map_bin, cmap="gray")
    plt.title("Anomaly Map (thresholded)")
    plt.axis("off")

    plt.suptitle(title)
    plt.show()


def _to_grid(x, im_size, patch_size):
    """
    x: anomaly_scores or anomaly_map; shapes allowed:
       - 1D (N,) with N = (im_size/patch_size)^2
       - 2D (H', W') with H'=W' = im_size/patch_size
    Returns a 2D grid upsampled to (im_size, im_size).
    """
    Hc = im_size // patch_size  # coarse grid size
    if x.ndim == 1:
        x = x.reshape(Hc, Hc)
    # upsample using nearest (exact tiling of patches)
    return np.kron(x, np.ones((patch_size, patch_size), dtype=x.dtype))

def visualize_triplets_grid(anomaly_list, test_dataset, IM_SIZE=272, patch_size=16, cmap='jet'):
    """
    anomaly_list: list of (anomaly_map, anomaly_scores) per sample
                  - anomaly_map: [H',W'] or [N]
                  - anomaly_scores: [N] or [H',W']
    test_dataset.paths[i] should give the image path for row i
    """
    num_rows = len(anomaly_list)
    fig, axes = plt.subplots(num_rows, 3, figsize=(12, 4 * num_rows))
    if num_rows == 1:
        axes = np.expand_dims(axes, axis=0)  # make 2D for consistent indexing

    for i, (anomaly_map, anomaly_scores) in enumerate(anomaly_list):
        # Load original image
        orig = Image.open(test_dataset.paths[i]).convert("RGB").resize((IM_SIZE, IM_SIZE))
        orig_np = np.array(orig)

        # Ensure numpy
        if hasattr(anomaly_scores, "detach"):
            anomaly_scores = anomaly_scores.detach().cpu().numpy()
        if hasattr(anomaly_map, "detach"):
            anomaly_map = anomaly_map.detach().cpu().numpy()

        # Build upsampled maps
        score_up = _to_grid(anomaly_scores, IM_SIZE, patch_size)
        mask_up  = _to_grid(anomaly_map,    IM_SIZE, patch_size)

        # Normalize scores to 0..1 for display
        smin, smax = float(score_up.min()), float(score_up.max())
        score_disp = (score_up - smin) / (smax - smin + 1e-8)

        # --- Col 1: original
        ax = axes[i, 0]
        ax.imshow(orig_np)
        ax.set_title(f"Image {i}")
        ax.axis('off')

        # --- Col 2: heatmap (scores) overlay
        ax = axes[i, 1]
        ax.imshow(orig_np)
        im = ax.imshow(score_disp, cmap=cmap, alpha=0.45, vmin=0.0, vmax=1.0)
        ax.set_title("Anomaly score")
        ax.axis('off')

        # --- Col 3: binary/soft mask overlay
        ax = axes[i, 2]
        ax.imshow(orig_np)
        # if your anomaly_map is binary, this will show regions; if soft, it’ll appear as heat
        ax.imshow(mask_up, cmap='Reds', alpha=0.35)
        ax.set_title("Anomaly map")
        ax.axis('off')

    # Single colorbar for the score heatmaps
    cbar = fig.colorbar(im, ax=axes[:, 1].ravel().tolist(), fraction=0.02, pad=0.02)
    cbar.set_label('Anomaly score (normalized)')

    plt.tight_layout()
    plt.show()


def _lift_to_PP(x: torch.Tensor) -> torch.Tensor:
    """
    x: [B, H, W] or [B, P]
    returns: [B, P, P] by flattening to [B, P] then repeating across a new axis
    Note: This is a display/shape utility (tiles per-patch scores), not pairwise math.
    """
    if x.dim() == 3:   # [B, H, W] -> [B, P]
        B, H, W = x.shape
        x = x.view(B, H * W)
    elif x.dim() == 2: # [B, P]
        B, P = x.shape
    else:
        raise ValueError(f"Expected [B,H,W] or [B,P], got {tuple(x.shape)}")

    B, P = x.shape
    return x.unsqueeze(-1).expand(B, P, P)  # [B, P, P]