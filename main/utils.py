from torchvision import transforms
from PIL import Image
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

class ImageOnlyDataset(Dataset):
    def __init__(self, root, transform=None, recursive=True,
                 exts=(".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")):
        self.root = Path(root)
        self.transform = transform
        it = self.root.rglob("*") if recursive else self.root.glob("*")
        self.paths = sorted([p for p in it if p.suffix.lower() in exts])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img

def make_transform(resize_size: int = 640):
    to_tensor = transforms.ToTensor()
    resize = transforms.Resize((resize_size, resize_size), antialias=True)
    normalize = transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    return transforms.Compose([to_tensor, resize, normalize])

def load_image(image_path: str):
    img = Image.open(image_path)
    return img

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