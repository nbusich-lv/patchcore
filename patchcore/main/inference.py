import torch
import numpy as np
import torch.nn.functional as F
from utils import _lift_to_PP

def safe_l2_normalize(x, dim=-1, eps=1e-8):
    return x / (x.norm(p=2, dim=dim, keepdim=True).clamp_min(eps))

# def compare_patches(nominal_patchtokens: torch.Tensor,  # [N, P, D]
#                     test_patchtokens: torch.Tensor      # [B, P, D]
#                    ) -> torch.Tensor:
#     """
#     Returns:
#         distances: [B, P], 1 - max cosine similarity to any nominal patch at the same position.
#     """
#     n = F.normalize(nominal_patchtokens, p=2, dim=2)  # [N, P, D]
#     t = F.normalize(test_patchtokens,   p=2, dim=2)   # [B, P, D]

#     # Broadcast to [B, N, P, D] and compute cosine along D -> [B, N, P]
#     sim = F.cosine_similarity(t.unsqueeze(1), n.unsqueeze(0), dim=3)  # [B, N, P]

#     # Nearest neighbor over the nominal set -> [B, P]
#     sim_max, _ = sim.max(dim=1)
#     distance = 1.0 - sim_max
#     return distance  # [B, P]


def compare_patches(nominal_patchtokens: torch.Tensor,  # [N, P, D]
                           test_patchtokens: torch.Tensor      # [B, P, D]
                          ) -> torch.Tensor:
    """
    Compare each test patch against *all* nominal patches (any position).
    Returns:
        distances: [B, P], 1 - max cosine similarity to any nominal patch.
    """

    n = safe_l2_normalize(nominal_patchtokens, p=2, dim=2)  # [N, P, D]
    t = safe_l2_normalize(test_patchtokens,   p=2, dim=2)   # [B, P, D]

    # Flatten nominal patches across N and P
    n_flat = n.reshape(-1, n.shape[-1])               # [N*P, D]

    # Compute cosine similarity for each test patch
    # t -> [B*P, D], sim -> [B*P, N*P]
    sim = torch.matmul(t.reshape(-1, t.shape[-1]), n_flat.T)

    # Get max similarity across all nominal patches
    sim_max, _ = sim.max(dim=1)                       # [B*P]

    # Convert to distance
    distance = 1.0 - sim_max
    return distance.view(t.shape[0], t.shape[1])      # [B, P]


def self_comparison(
    F_img: torch.Tensor,   # [B, N, D], L2-normalized patch features per test image
    H: int, W: int,        # patch grid (N = H*W)
    topk: int = 3,         # top-K nonlocal self-similarities to average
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


# def compute_anomaly_map(
#     s_global: torch.Tensor,  # [B, P]
#     s_intra: torch.Tensor,   # [B, P]
#     H_p: int, W_p: int,      # patch grid
#     alpha: float = 0.5,      # weight on global (PatchCore) branch
#     threshold: float = None  # if None, return scores only
# ):
#     s_global = torch.min(s_global, dim=0).values.unsqueeze(0)
#     B, P = s_global.shape
#     assert s_intra.shape == (B, P), f"Expected s_intra shape of global:{(B,P)}, got {s_intra.shape}"
#     assert H_p * W_p == P

#     # Robust per-image normalization so scales are comparable
#     def robust_norm(x):
#         # x: [B, P] -> percentile-based normalization per image
#         p5  = x.quantile(0.05, dim=1, keepdim=True)
#         p95 = x.quantile(0.95, dim=1, keepdim=True)
#         xn = (x - p5) / (p95 - p5 + 1e-6)
#         return xn.clamp(min=-3, max=5)

#     g = robust_norm(s_global)
#     i = robust_norm(s_intra)
#     s_fused = alpha * g + (1 - alpha) * i            # [B, P]
#     S = s_fused.view(B, H_p, W_p)                    # [B, H_p, W_p]

#     if threshold is None:
#         return S# scores only

#     A = (S > threshold).to(S.dtype)# binary map
#     return A, S

@torch.inference_mode()
def build_train_bank(core_train_set: torch.Tensor, device=None):
    """
    core_train_set: [N, P, D] or [M, D]
    returns:
        bank: [M, D] L2-normalized on the given device
    """
    if core_train_set.dim() == 3:
        N, P, D = core_train_set.shape
        bank = core_train_set.reshape(N * P, D)
    elif core_train_set.dim() == 2:
        bank = core_train_set
    else:
        raise ValueError(f"Unexpected core_train_set shape: {tuple(core_train_set.shape)}")
    if device is not None:
        bank = bank.to(device, non_blocking=True)
    bank = safe_l2_normalize(bank, dim=-1)
    return bank  # [M, D]


@torch.inference_mode()
def compare_patches_bank(train_bank: torch.Tensor,   # [M, D], L2-normalized
                         test_embed:  torch.Tensor,   # [B, P, D]
                         chunk: int = 8192) -> torch.Tensor:
    """
    Returns:
        distances: [B, P] = 1 - max cosine similarity to any train patch.
    """
    B, P, D = test_embed.shape
    # L2-normalize tests, flatten to [B*P, D]
    test_flat = safe_l2_normalize(test_embed, dim=-1).reshape(B * P, D)

    # (Optional) lower precision for throughput/memory
    # Use bfloat16 on A100/H100; float16 if you're sure it’s safe for your GPU.
    # test_flat  = test_flat.to(torch.bfloat16)
    # train_bank = train_bank.to(torch.bfloat16)

    device = test_flat.device
    best_sim = torch.full((B * P,), -1.0, device=device)

    M = train_bank.size(0)
    for s in range(0, M, chunk):
        e = min(M, s + chunk)
        # [B*P, D] @ [D, chunk] -> [B*P, chunk]
        sims = test_flat @ train_bank[s:e].T
        # Update running max per test patch
        best_sim = torch.maximum(best_sim, sims.max(dim=1).values)

    distances = (1.0 - best_sim).reshape(B, P)  # cosine distance
    return distances

def compute_anomaly_map(
    s_global: torch.Tensor,  # [B, P] (from compare_patches)
    s_intra: torch.Tensor,   # [B, P] (from self_comparison)
    H_p: int, W_p: int,
    alpha: float = 0.5,
    threshold: float | None = None
):
    B, P = s_global.shape
    assert s_intra.shape == (B, P), f"Expected s_intra shape {(B,P)}, got {s_intra.shape}"
    assert H_p * W_p == P

    def robust_norm(x):
        p5  = x.quantile(0.05, dim=1, keepdim=True)
        p95 = x.quantile(0.95, dim=1, keepdim=True)
        return ((x - p5) / (p95 - p5 + 1e-6)).clamp(min=-3, max=5)

    def zscore_norm(x):
        mean = x.mean(dim=1, keepdim=True)
        std  = x.std(dim=1, keepdim=True) + 1e-6
        return ((x - mean) / std).clamp(min=-3, max=5)

    g = robust_norm(s_global)
    i = robust_norm(s_intra)

    g = zscore_norm(s_global)
    i = zscore_norm(s_intra)

    s_fused = alpha * g + (1 - alpha) * i          # [B, P]
    S = s_fused.view(B, H_p, W_p)                  # [B, H_p, W_p]

    if threshold is None:
        return S
    A = (S > threshold).to(S.dtype)
    return A, S


# def infer(model,
#           test_loader,
#           core_train_set,
#           H,
#           W,
#           topk=3,
#           radius=1,
#           alpha=0.5,
#           threshold=1.0,
#           device='cuda'):
#     model.to(device)
#     model.eval()
#     anomalies = []
#     with torch.inference_mode():
#         with torch.autocast(device, dtype=torch.bfloat16):
#             i=0
#             for batch in test_loader:
#                 batch = batch.to(device)
#                 result = model.forward_features(batch)
#                 test_embed = result['x_norm_patchtokens'] # (B, (H/16 * (W/16)), 768)

#                 # Compute distances between each test patch and all nominal patches
#                 # test_embed: (B, P, D), core_train_set: (N, P, D) -> distances: (B, P, N)
#                 train_distances = compare_patches(core_train_set, test_embed) # (B, P)
#                 self_distances = self_comparison(test_embed, H, W, topk=topk, exclude_radius=radius) # (P, P)
#                 #map, scores = compute_anomaly_map(train_distances,self_distance, threshold=threshold)
#                 A, S = compute_anomaly_map(train_distances, self_distances, H, W, alpha=alpha, threshold=threshold)
#                 A_PP = _lift_to_PP(A)  # [B, P, P]
#                 S_PP = _lift_to_PP(S)  # [B, P, P]

#                 for b in range(A_PP.shape[0]):
#                     anomalies.append((A_PP[b], S_PP[b]))  # each entry is [P, P]

#                 total_batches = len(test_loader)
#                 remaining = total_batches - i - 1
#                 print(f"Processed batch {i+1}/{total_batches} (batch size: {batch.shape[0]}), {remaining} batches remaining, found {A.sum().item()} anomalous patches")
#                 i+=1
#     return anomalies


def infer(model,
          test_loader,
          core_train_set,
          H, W,
          topk=3,
          radius=1,
          alpha=0.5,
          threshold=1.0,
          device='cuda'):

    # Ensure integers
    H = int(H); W = int(W)

    model.to(device).eval()

    # ---- Build the nominal memory bank ONCE ----
    train_bank = build_train_bank(core_train_set, device=device)  # [M, D]

    anomalies = []
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    with torch.inference_mode():
        # bfloat16 is usually safe on A100/H100; if you see NaNs on other GPUs, drop the autocast or switch to float16 carefully.
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            total_batches = len(test_loader)
            for i, batch in enumerate(test_loader, 1):
                batch = batch.to(device, non_blocking=True)
                result = model.forward_features(batch)
                test_embed = result['x_norm_patchtokens']  # [B, P, D]

                # ---- Global (PatchCore-like) distances via bank + chunking ----
                s_global = compare_patches_bank(train_bank, test_embed, chunk=8192)  # [B, P]

                # ---- Intra-image self-comparison (you already chunk rows there) ----
                s_intra = self_comparison(test_embed, H, W, topk=topk, exclude_radius=radius)

                A, S = compute_anomaly_map(s_global, s_intra, H, W, alpha=alpha, threshold=threshold)

                A_PP = _lift_to_PP(A)  # [B, P, P]
                S_PP = _lift_to_PP(S)  # [B, P, P]
                for b in range(A_PP.shape[0]):
                    anomalies.append((A[b].reshape(-1), S[b].reshape(-1)))

                remaining = total_batches - i
                print(f"Processed batch {i}/{total_batches} (bs={batch.shape[0]}), "
                      f"{remaining} left, found {A.sum().item()} anomalous patches")

    return anomalies