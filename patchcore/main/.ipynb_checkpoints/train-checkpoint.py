import torch

def train(model,
          train_loader,
          coreset_size=0.25,
          device='cuda'):
    model.to(device)
    model.eval()
    with torch.inference_mode():
        with torch.autocast(device, dtype=torch.bfloat16):
            i=1
            results=[]
            for batch in train_loader:
                print(f"Processed {i*train_loader.batch_size} of {len(train_loader.dataset)} images")
                batch = batch.to(device)
                # Each Image is separated into 16x16 patches represented by a 768-dim vector
                train_embed = (model.forward_features(batch))['x_norm_patchtokens'] # (B, (H/16 * (W/16)), 768)
                results.append(train_embed)
                i+=1
    return torch.cat(results, dim=0)  # (N, P, D) where N is number of images, P is number of patches per image, D is embedding dimension


