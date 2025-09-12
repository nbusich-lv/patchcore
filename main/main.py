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
from eval import evaluate_and_save

def main():
    ROOT = r"C:\Users\nusich\Documents\Coding\patchcore"
    TRAIN_PATH = os.path.join(ROOT, "data", "train")
    TEST_PATH = os.path.join(ROOT, "data", "test")
    MODEL_PATH = os.path.join(ROOT, "models", "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
    REPO_DIR = r"C:\Users\nusich\Documents\Coding\dinov3"

    IM_SIZE=280

    train_dataset = ImageOnlyDataset(TRAIN_PATH, transform=make_transform(resize_size=IM_SIZE), recursive=True)
    test_dataset = ImageOnlyDataset(TEST_PATH, transform=make_transform(resize_size=IM_SIZE), recursive=True)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    print("Done loading dataloaders, starting model...")
    print(f"Dataloaders: Train size {len(train_dataset)}, Test size {len(test_dataset)}")

    model = torch.hub.load(REPO_DIR, 'dinov3_vitb16', source='local', weights=MODEL_PATH)
    
    print("Done loading model, starting training...")

    #full_train_set = train(model, train_loader, device='cpu')
    #torch.save(full_train_set, os.path.join(ROOT, "full_train_set.pt"))
    full_train_set = torch.load("full_train_set.pt")
    core_train_set = full_train_set#[:int(0.25 * len(full_train_set))] # REPLACE WITH CORESET SELECTION
    anomaly_list = infer(model, test_loader, core_train_set, alpha=0.5, threshold=1.812, device='cpu') # List of (anomaly_map, anomaly_scores) tuples for each batch
    torch.save(anomaly_list, os.path.join(ROOT, "anomaly_list.pt"))
    print("Anomaly results saved to anomaly_list.pt")
    
    cars=["2025-04-09_18-20",

        "2025-04-25_11-00",
        "2025-04-25_11-20",
        "2025-04-25_11-40",

        "2025-04-25_12-00",
        "2025-04-25_12-20",
        "2025-04-25_12-40",

        "2025-04-25_13-00",
        "2025-04-25_13-20",
        "2025-04-25_13-40",

        "2025-04-25_14-00",
        "2025-04-25_14-20",
        "2025-04-25_14-40",

        "2025-04-25_15-00",
        "2025-04-25_15-20",
        "2025-04-25_15-40",

        "2025-04-25_16-00",
        "2025-04-25_16-20",
        "2025-04-25_16-40",

        "2025-04-25_17-00",
        "2025-04-25_17-20",
        "2025-04-25_17-40"
        ]
        # deer 
    deer= ["2025-04-20_11-40",
        "2025-04-18_18-00"]
    
    positive_ids = set(cars) | set(deer)

    test_paths = getattr(test_loader.dataset, "paths", None)
    if test_paths is None:
        # Fallback: create your own list while iterating through dataset indices
        test_paths = [test_loader.dataset.samples[i][0] for i in range(len(test_loader.dataset))]

    # Evaluate + tune threshold
    out_dir = os.path.join(ROOT, "eval_out")
    best_thr, summary, per_image = evaluate_and_save(
        anomaly_list=anomaly_list,
        test_paths=test_paths,
        positive_ids_set=positive_ids,
        out_dir=out_dir
    )

    print("\nDone.")
    # Show image if there was anomaly detected:
    # Show images with detected anomalies
    print("\nDisplaying images with anomalies...")
    for i, (anomaly_map, anomaly_scores) in enumerate(anomaly_list):
        # Check if any anomaly score is above threshold
        if torch.max(anomaly_scores) > 1.812:
            original_img = Image.open(test_dataset.paths[i]).convert("RGB")
            original_img = original_img.resize((IM_SIZE, IM_SIZE))
            original_img = np.array(original_img)

            show_anomaly_results(original_img, anomaly_scores.cpu().numpy(), anomaly_map.cpu().numpy(), 
                                patch_size=16, title=f"Anomaly Visualization {i}")
            plt.show()
    
    

if __name__ == "__main__":
    main()



