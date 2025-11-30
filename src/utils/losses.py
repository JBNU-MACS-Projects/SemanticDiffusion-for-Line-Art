import torch
import torch.nn as nn
import torch.nn.functional as F


class PanelDiffLoss(nn.Module):
    """
    Implements the combined loss function from Section 2.8:
    L = L_diff + lambda_id * L_id + lambda_cons * L_cons
    """

    def __init__(self, lambda_id=1.0, lambda_cons=0.5, margin=0.2):
        super().__init__()
        self.lambda_id = lambda_id
        self.lambda_cons = lambda_cons
        self.margin = margin
        self.mse = nn.MSELoss()

    def forward(
            self,
            pred_noise,
            target_noise,
            pred_features=None,
            target_features=None,
            neg_features=None,
            prev_panel_features=None
    ):
        """
        Args:
            pred_noise: (B, C, H, W) Predicted noise epsilon_theta
            target_noise: (B, C, H, W) Ground truth noise

            # For Auxiliary Losses (calculated on estimated x_0)
            pred_features: (B, D) Features of character c in current panel t (generated)
            target_features: (B, D) Features of character c in current panel t (GT or reference)
            neg_features: (B, D) Features of different character (negative sample)
            prev_panel_features: (B, D) Features of character c in panel t-1
        """
        loss_dict = {}

        # 1. Diffusion Loss (Eq. 79) [cite: 2340]
        # L_diff = E || epsilon_hat - epsilon ||^2
        l_diff = self.mse(pred_noise, target_noise)
        loss_dict["loss_diff"] = l_diff

        total_loss = l_diff

        # 2. Identity Loss (Eq. 80) [cite: 2345]
        # Contrastive loss: Pull same character closer, Push different character away
        # L_id = max(0, ||f - f'|| - ||f - f_neg|| + delta)
        if self.lambda_id > 0 and pred_features is not None and target_features is not None and neg_features is not None:
            pos_dist = F.pairwise_distance(pred_features, target_features)
            neg_dist = F.pairwise_distance(pred_features, neg_features)

            l_id = torch.mean(torch.relu(pos_dist - neg_dist + self.margin))
            loss_dict["loss_id"] = l_id
            total_loss += self.lambda_id * l_id

        # 3. Temporal Consistency Loss (Eq. 81) [cite: 2351]
        # Penalizes deviation from previous panel's dynamic feature
        # L_cons = || f_t,c - f_t-1,c ||_2
        if self.lambda_cons > 0 and pred_features is not None and prev_panel_features is not None:
            l_cons = torch.mean(F.pairwise_distance(pred_features, prev_panel_features))
            loss_dict["loss_cons"] = l_cons
            total_loss += self.lambda_cons * l_cons

        loss_dict["total_loss"] = total_loss
        return loss_dict