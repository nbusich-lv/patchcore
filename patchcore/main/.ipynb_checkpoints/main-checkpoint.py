import torch
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from utils import ImageOnlyDataset, make_transform
from train import train
from inference import infer
import numpy as np
import os
from utils import show_anomaly_results
from eval import save_eval_results
from pathlib import Path
import torch.hub as _hub

def main():
    # ---------- GENERAL -----------
    THRESHOLD = 4.17
    IM_SIZE = 280
    ALPHA = 0.75  # Weight on global, 1 = no self
    TOPK = 1
    RADIUS = 1
    # ---------- GENERAL -----------

    # ---------- LOADERS -----------
    WORKERS = 4
    TEST_BATCH = 32
    TRAIN_BATCH = 64
    BASE = Path.home()
    ROOT = BASE
    DATA_ROOT = BASE / "data" / "delphire" / "mock_install"
    # DATA_ROOT = BASE / "data" / "delphire" / "site_0"
    TRAIN_PATH = str(DATA_ROOT / "norm")
    TEST_PATH = str(DATA_ROOT / "all_site_0" / "split_1")
    # TEST_PATH = str(DATA_ROOT / "test")
    ANOM_FOLDER = os.path.expanduser("~/data/delphire/site_0/anom")
    # ---------- LOADERS -----------

    # ---------- DINOV3 -----------
    MODEL_PATH = str(BASE / "patchcore" / "models" / "encoder" / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
    REPO_DIR = str(BASE / "dinov3")
    REPO_DIR = str(REPO_DIR)
    # ---------- DINOV3 -----------

    # ---------- MISC -----------
    PRETRAIN_PATH = BASE / "patchcore" / "models" / "patchcore" / "d0_model.pt"
    IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    H = IM_SIZE//16
    W = IM_SIZE//16
    # ---------- MISC -----------

    train_dataset = ImageOnlyDataset(TRAIN_PATH, transform=make_transform(resize_size=IM_SIZE), recursive=True)
    test_dataset = ImageOnlyDataset(TEST_PATH, transform=make_transform(resize_size=IM_SIZE), recursive=True)

    train_loader = DataLoader(train_dataset, batch_size=TRAIN_BATCH, shuffle=False, num_workers=WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=TEST_BATCH, shuffle=False, num_workers=WORKERS)

    print(f"Dataloaders: Train size {len(train_dataset)}, Test size {len(test_dataset)}")

    def _load_local_weights(url, *args, **kwargs):
        print(f"[hub patch] Using local weights: {MODEL_PATH}")
        return torch.load(MODEL_PATH, map_location=DEVICE)

    _hub.load_state_dict_from_url = _load_local_weights
    model = torch.hub.load(REPO_DIR, 'dinov3_vitb16', source='local', weights=MODEL_PATH)
    model.eval()

    #full_train_set = train(model, train_loader, device=DEVICE)
    #torch.save(full_train_set, os.path.join(ROOT, "patchcore", "models", "patchcore", "d0_model.pt"))
    full_train_set = torch.load(PRETRAIN_PATH)
    core_train_set = full_train_set  # REPLACE WITH CORESET SELECTION
    anomaly_list = infer(model, test_loader, core_train_set, H=H, W=W, topk=TOPK, radius=RADIUS, alpha=ALPHA, threshold=THRESHOLD, device=DEVICE)

    print("Anomaly results saved")

    out_dir = save_eval_results(
        anom_folder=ANOM_FOLDER,
        test_loader=test_loader,
        anomaly_list=anomaly_list,
        threshold=THRESHOLD,
        out_base_dir=os.path.join(ROOT, "eval_out"),
        im_size=IM_SIZE,
        patch_size=16,
        max_crops_per_image=1
    )

    print("\nDone.")

if __name__ == "__main__":
    main()



