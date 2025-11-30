import torch
import torch.nn.functional as F

try:
    from pytorch_msssim import ms_ssim
except ImportError:
    print("Warning: pytorch_msssim not installed. ms_ssim metric will fail.")


    def ms_ssim(*args, **kwargs):
        return torch.tensor(0.0)


def calculate_drift(features_t, features_next):
    """
    Calculates Identity Drift (Eq. 84).
    Drift(t, c) = || f_t,c - f_t+1,c ||_2

    Args:
        features_t: (N, D) Dynamic features at time t
        features_next: (N, D) Dynamic features at time t+1
    Returns:
        float: Mean drift value
    """
    if features_t.size(0) == 0 or features_next.size(0) == 0:
        return 0.0

    dist = F.pairwise_distance(features_t, features_next)
    return dist.mean().item()


def calculate_confusion_rate(pred_features, gt_features_dict):
    """
    Calculates Confusion Rate for multi-character panels.
    Checks if pred_feature for character C is closer to GT of C' (where C != C').

    Args:
        pred_features: dict {char_id: feature_tensor (1, D)}
        gt_features_dict: dict {char_id: feature_tensor (1, D)} (All chars in the panel)
    Returns:
        int: Number of confused characters
        int: Total characters evaluated
    """
    confusion_count = 0
    total_count = 0

    char_ids = list(gt_features_dict.keys())
    if len(char_ids) < 2:
        return 0, 0  # Confusion requires at least 2 characters [cite: 3001]

    # Normalize GT features for cosine similarity
    gt_matrix = torch.cat([gt_features_dict[cid] for cid in char_ids], dim=0)  # (N_chars, D)
    gt_matrix = F.normalize(gt_matrix, p=2, dim=1)

    for cid, feat in pred_features.items():
        if cid not in gt_features_dict:
            continue

        feat = F.normalize(feat, p=2, dim=1)  # (1, D)

        # Compute cosine similarity to all GT characters in this panel
        # (1, D) @ (D, N) -> (1, N)
        sims = torch.mm(feat, gt_matrix.t()).squeeze(0)

        # Find index of best match
        best_match_idx = torch.argmax(sims).item()
        matched_cid = char_ids[best_match_idx]

        # If best match is NOT the target character, it's a confusion
        if matched_cid != cid:
            confusion_count += 1

        total_count += 1

    return confusion_count, total_count


def calculate_ms_ssim(img1, img2):
    """
    Wrapper for MS-SSIM calculation.
    Expects images in range [0, 1].
    """
    # Assuming img1, img2 are tensors (B, C, H, W) normalized to [0, 1]
    return ms_ssim(img1, img2, data_range=1.0, size_average=True).item()