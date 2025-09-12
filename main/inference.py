import torch
import numpy as np
import torch.nn.functional as F

def compare_patches(nominal_patchtokens, test_patchtokens):
    """
    Inputs:
      nominal_patchtokens: [B, P, D], P = number of patches per image
      test_patchtokens: [1, P, D] 
    Outputs:
        distances: [B, P] distance between each nominal patch and the test patch 
    """
    n = nominal_patchtokens
    t = test_patchtokens

    # Normalize the patch tokens
    n = F.normalize(n, p=2, dim=2)  # [B, P, D]
    t = F.normalize(t, p=2, dim=2)  # [1, P, D]

    # Similarity between patches
    distance = F.cosine_similarity(t, n, dim=2) # [B, P]

    distance = 1 - distance  # High numbers correspond to dissimilar patches
    return distance

def self_comparison(
    F_img: torch.Tensor,   # [B, N, D], L2-normalized patch features per test image
    H: int, W: int,        # patch grid (N = H*W)
    topk: int = 2,         # top-K nonlocal self-similarities to average
    exclude_radius: int = 1,   # Chebyshev radius to exclude (local window)
    chunk: int = 8192,         # rows-per-chunk for S = F F^T
) -> torch.Tensor:
    """
    Returns:
        s_intra: [B, H, W] where higher = more anomalous (fails to find buddies).
    Notes:
        - Uses cosine similarity (dot product of L2-normalized features).
        - Excludes local window of size (2r+1)^2 around each patch.
        - Robust to small valid counts: averages only finite, unmasked values.
    """
    device = F_img.device
    B, N, D = F_img.shape
    assert H * W == N, "H*W must equal N (number of patches)"

    # ---- Build (once) a boolean mask that says which j are valid for each i ----
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    coords = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1).to(device)  # [N,2]
    # Chebyshev distance (max of |dy|,|dx|)
    dxy = (coords[:, None, :] - coords[None, :, :]).abs()                      # [N,N,2]
    cheb = dxy.max(dim=-1).values                                              # [N,N]
    # Exclude self and window <= r
    valid_mask_full = cheb > exclude_radius                                    # [N,N]
    # (No batch dim needed; same spatial mask for all images)

    # K cannot exceed the number of valid comparisons (N - (2r+1)^2 at interior)
    Kmax = min(topk, max(1, N - min(N, (2*exclude_radius+1)**2)))

    s_intra = torch.empty(B, N, device=device)

    for b in range(B):
        Fb = F_img[b]  # [N, D]

        # We’ll compute S = Fb @ Fb^T by row-chunks to control memory.
        means = []
        for start in range(0, N, chunk):
            end = min(N, start + chunk)
            # [n_chunk, D] @ [D, N] -> [n_chunk, N]
            S_block = Fb[start:end] @ Fb.t()

            # Mask out local window (and self) for these rows
            mask_block = valid_mask_full[start:end]  # [n_chunk, N]
            S_block = S_block.masked_fill(~mask_block, float("-inf"))

            # Take per-row top-K among *valid* entries only
            # (topk will return -inf for rows with <K valid entries)
            topk_vals, _ = torch.topk(S_block, k=Kmax, dim=-1)
            # Average only finite values (exclude -inf)
            is_finite = torch.isfinite(topk_vals)
            finite_sum = torch.where(is_finite, topk_vals, torch.zeros_like(topk_vals)).sum(dim=-1)
            finite_cnt = is_finite.sum(dim=-1).clamp(min=1)
            mean_vals = finite_sum / finite_cnt  # [n_chunk]

            means.append(mean_vals)

        mean_topk = torch.cat(means, dim=0)  # [N]
        s_intra[b] = 1.0 - mean_topk         # higher => more anomalous
    return s_intra


def compute_anomaly_map(
    s_global: torch.Tensor,  # [B, P]
    s_intra: torch.Tensor,   # [B, P]
    H_p: int, W_p: int,      # patch grid
    alpha: float = 0.7,      # weight on global (PatchCore) branch
    threshold: float = None  # if None, return scores only
):
    s_global = torch.min(s_global, dim=0).values.unsqueeze(0)
    B, P = s_global.shape
    assert s_intra.shape == (B, P), f"Expected s_intra shape of global:{(B,P)}, got {s_intra.shape}"
    assert H_p * W_p == P

    # Robust per-image normalization so scales are comparable
    def robust_norm(x):
        # x: [B, P] -> percentile-based normalization per image
        p5  = x.quantile(0.05, dim=1, keepdim=True)
        p95 = x.quantile(0.95, dim=1, keepdim=True)
        xn = (x - p5) / (p95 - p5 + 1e-6)
        return xn.clamp(min=-3, max=5)

    g = robust_norm(s_global)
    i = robust_norm(s_intra)
    s_fused = alpha * g + (1 - alpha) * i            # [B, P]
    S = s_fused.view(B, H_p, W_p)                    # [B, H_p, W_p]

    if threshold is None:
        return S# scores only

    A = (S > threshold).to(S.dtype)# binary map
    return A, S


def infer(model,
          test_loader,
          core_train_set,
          alpha=0.5,
          threshold=0.5,
          device='cuda'):
    model.to(device)
    model.eval()
    anomalies = []
    with torch.inference_mode():
        with torch.autocast(device, dtype=torch.bfloat16):
            i=0
            for batch in test_loader:
                batch = batch.to(device)
                result = model.forward_features(batch)
                test_embed = result['x_norm_patchtokens'] # (B, (H/16 * (W/16)), 768)
                
                # Compute distances between each test patch and all nominal patches
                # test_embed: (B, P, D), core_train_set: (N, P, D) -> distances: (B, P, N)
                train_distances = compare_patches(core_train_set, test_embed) # (B, P)
                self_distances = self_comparison(test_embed, 17, 17) # (P, P)
                #map, scores = compute_anomaly_map(train_distances,self_distance, threshold=threshold)
                map, scores = compute_anomaly_map(train_distances, self_distances, 17, 17, alpha=alpha, threshold=threshold)
                anomalies.append((map, scores))
                total_batches = len(test_loader)
                remaining = total_batches - i - 1
                print(f"Processed batch {i+1}/{total_batches} (batch size: {batch.shape[0]}), {remaining} batches remaining, found {map.sum().item()} anomalous patches")
                i+=1
    return anomalies