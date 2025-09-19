from torchvision import transforms
import torchvision
import torch
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from PIL import Image, ImageFile
import torch
from torch.utils.data import Dataset, DataLoader

REPO_DIR = r"C:\Users\nusich\Documents\Coding\dinov3"
MODEL_PATH = r"C:\Users\nusich\Documents\Coding\patchcore\dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
TRAIN_PATH = r"C:\Users\nusich\Documents\Coding\patchcore\ims"

dinov3_vitb16 = torch.hub.load(REPO_DIR, 'dinov3_vitb16', source='local', weights=MODEL_PATH)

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

class ImageOnlyDataset(Dataset):
    def __init__(self, root, transform=None, recursive=True,
                 exts=(".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")):
        self.root = Path(root)
        self.transform = transform
        # collect files (sorted for reproducibility)
        it = self.root.rglob("*") if recursive else self.root.glob("*")
        self.paths = sorted([p for p in it if p.suffix.lower() in exts])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        # return just the image; or (img, str(path)) if you want the filename
        return img

# usage
# transform = make_transform()  # your existing normalization/ToTensor
dataset = ImageOnlyDataset(TRAIN_PATH, transform=make_transform(), recursive=True)
loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)


imgs = next(iter(loader))

with torch.inference_mode():
    with torch.autocast('cuda', dtype=torch.bfloat16):
        batch_imgs = imgs

        # Each Image is separated into 16x16 patches represented by a 768-dim vector
        pred = (dinov3_vitb16.forward_features(batch_imgs))['x_norm_patchtokens'] # (B, (H/16 * (W/16)), 768)

print(pred.shape)  # torch.Size([32, 1600, 768])

