# Adaptive Neural Transformations for Anomaly Detection (NeuTraL-AD Extension)
# Research Extension: Adaptive Transformation Importance Scoring
#
# Two weighting mechanisms are provided:
#   1. TransformationScorer  -- learnable, input-dependent importance scorer (v1).
#   2. ReliabilityTracker    -- parameter-free, label-free reliability weighting (v2, ARW).
#
# Why v2 exists
# -------------
# v1 trained the scorer by back-propagating the weighted DCL loss into the weights.
# The weighted loss is  sum_k w_k * l_k  with w = softmax(.), so dL/dw_k is proportional
# to l_k: minimising it pushes probability mass onto the transformation with the
# *smallest* divergence, i.e. the one that is easiest to align with the anchor. On
# normal-only training data the easiest transformation is the one closest to the
# identity map, so the scorer is trained to ignore the informative transformations and
# the anomaly score loses contrast.
#
# v2 therefore (a) detaches the weights from the DCL gradient and (b) derives the
# weights from label-free statistics of the per-transformation divergence measured on
# the normal training set: transformations whose divergence varies across normal samples
# (high coefficient of variation) carry sample-specific signal and are trustworthy,
# whereas transformations with a large but nearly constant divergence only add a bias
# term to every score.

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformationScorer(nn.Module):
    """
    Transformation Importance Scorer for NeuTraL-AD.

    Evaluates the usefulness and relevance of K learned neural transformations
    relative to the anchor representation z_0.

    Inputs:
        zs: Tensor of shape (B, K+1, z_dim) or (B, K, z_dim)
            - If (B, K+1, z_dim): zs[:, 0] is original anchor z_0, zs[:, 1:] are K transformations.
            - If z_0 is passed explicitly: z_0 of shape (B, z_dim) and z_trans of shape (B, K, z_dim).

    Outputs:
        raw_scores: Tensor of shape (B, K) - unnormalized scalar scores per transformation
        weights: Tensor of shape (B, K) - Softmax-normalized importance weights (sum to 1.0 per sample)
    """

    def __init__(self, z_dim=64, num_trans=11, h_dim=32, tau=1.0):
        super(TransformationScorer, self).__init__()
        self.z_dim = z_dim
        self.num_trans = num_trans
        self.h_dim = h_dim
        self.tau = tau

        # Feature interaction dimension: [z_0 || z_k || z_0 * z_k] -> 3 * z_dim
        in_dim = 3 * z_dim

        # Differentiable 2-layer scoring MLP with LayerNorm and GELU
        self.net = nn.Sequential(
            nn.Linear(in_dim, h_dim),
            nn.LayerNorm(h_dim),
            nn.GELU(),
            nn.Linear(h_dim, 1)
        )

    def forward(self, zs, z_0=None, verbose=False):
        """
        Forward pass to compute scalar scores and normalized weights.
        """
        if z_0 is None:
            # zs contains anchor at index 0 and K transformations at indices 1..K
            assert zs.dim() == 3, f"Expected 3D tensor (B, K+1, z_dim), got shape {zs.shape}"
            z_0 = zs[:, 0]          # Shape: (B, z_dim)
            z_trans = zs[:, 1:]     # Shape: (B, K, z_dim)
        else:
            z_trans = zs            # Shape: (B, K, z_dim)

        B, K, D = z_trans.shape
        assert D == self.z_dim, f"Dimension mismatch: expected z_dim={self.z_dim}, got {D}"

        # Expand anchor z_0 to match K transformations: (B, K, z_dim)
        z_0_expanded = z_0.unsqueeze(1).expand(-1, K, -1)

        # Bilinear element-wise interaction feature
        interaction = z_0_expanded * z_trans  # (B, K, z_dim)

        # Concatenate features along feature dimension: (B, K, 3*z_dim)
        feat = torch.cat([z_0_expanded, z_trans, interaction], dim=-1)

        # Compute raw scalar score per transformation: (B, K, 1) -> (B, K)
        raw_scores = self.net(feat).squeeze(-1)

        # Differentiable temperature-scaled Softmax normalization across the K transformations
        weights = F.softmax(raw_scores / self.tau, dim=-1)

        if verbose:
            self.print_summary(raw_scores, weights)

        return raw_scores, weights

    def format_summary(self, raw_scores, weights):
        """
        Format scores and weights for debugging and logging.
        """
        # Average across batch dimension
        mean_scores = raw_scores.mean(dim=0).detach().cpu()
        mean_weights = weights.mean(dim=0).detach().cpu()

        K = len(mean_scores)
        lines = []
        lines.append("=" * 60)
        lines.append(f"Adaptive Transformation Scoring Summary (K={K}):")
        lines.append("-" * 60)
        for i in range(K):
            lines.append(f"Transformation {i+1:2d} -> score: {mean_scores[i]:+8.4f} -> weight: {mean_weights[i]:.4f}")
        lines.append("-" * 60)
        lines.append(f"Weight Sum across K={K}: {mean_weights.sum().item():.4f}")
        lines.append("=" * 60)
        return "\n".join(lines)

    def print_summary(self, raw_scores, weights):
        print(self.format_summary(raw_scores, weights))


class ReliabilityTracker(nn.Module):
    """Label-free per-transformation reliability statistics (ARW).

    Maintains an exponential moving average of the first and second moments of the
    per-transformation DCL divergence, measured on the (normal-only) training data.
    From those moments a scalar importance is derived per transformation:

        criterion='cv'   -> std / |mean|     (default: scale-free sample discriminability)
        criterion='std'  -> std
        criterion='mean' -> |mean|

    The importance vector is turned into weights that sum to one, optionally sharpened
    by a temperature `tau` (w ~ s ** (1/tau)) and floored by `weight_floor` so that no
    transformation is ever fully discarded.

    Buffers are registered so that the statistics move with `.to(device)` and are part
    of `state_dict()`.
    """

    CRITERIA = ('cv', 'std', 'mean')

    def __init__(self, num_trans, momentum=0.9, criterion='cv', tau=1.0, weight_floor=0.0):
        super(ReliabilityTracker, self).__init__()
        if criterion not in self.CRITERIA:
            raise ValueError(f"Unknown reliability criterion '{criterion}', expected one of {self.CRITERIA}")
        self.num_trans = num_trans
        self.momentum = momentum
        self.criterion = criterion
        self.tau = tau
        self.weight_floor = weight_floor

        self.register_buffer('mean', torch.ones(num_trans))
        self.register_buffer('sq_mean', torch.ones(num_trans))
        self.register_buffer('seen', torch.zeros(1))

    @torch.no_grad()
    def update(self, loss_k):
        """Update the running statistics from a (B, K) tensor of per-transformation losses."""
        loss_k = loss_k.detach().float()
        batch_mean = loss_k.mean(dim=0).to(self.mean.device, self.mean.dtype)
        batch_sq = (loss_k ** 2).mean(dim=0).to(self.mean.device, self.mean.dtype)
        m = self.momentum
        if float(self.seen) == 0.0:
            self.mean.copy_(batch_mean)
            self.sq_mean.copy_(batch_sq)
            self.seen.fill_(1.0)
        else:
            self.mean.mul_(m).add_(batch_mean, alpha=1.0 - m)
            self.sq_mean.mul_(m).add_(batch_sq, alpha=1.0 - m)

    def statistics(self):
        """Per-transformation importance statistic, shape (K,)."""
        var = (self.sq_mean - self.mean ** 2).clamp_min(1e-8)
        std = var.sqrt()
        if self.criterion == 'std':
            stat = std
        elif self.criterion == 'mean':
            stat = self.mean.abs()
        else:  # 'cv'
            stat = std / self.mean.abs().clamp_min(1e-6)
        return stat

    def weights(self):
        """Normalised transformation weights, shape (K,), summing to 1."""
        stat = self.statistics().clamp_min(0.0)
        if self.tau != 1.0:
            stat = stat ** (1.0 / self.tau)
        total = stat.sum()
        if float(total) <= 0.0:
            w = torch.full_like(stat, 1.0 / self.num_trans)
        else:
            w = stat / total
        if self.weight_floor > 0.0:
            w = (1.0 - self.weight_floor) * w + self.weight_floor / self.num_trans
        return w


def uniform_weights(num_trans, device=None, dtype=torch.float32):
    """Uniform transformation weights of shape (K,)."""
    return torch.full((num_trans,), 1.0 / num_trans, device=device, dtype=dtype)


def weights_entropy(weights, eps=1e-8):
    """Shannon entropy of (possibly batched) transformation weights.

    Accepts (K,) or (B, K) and returns a scalar averaged over the batch.
    """
    return -(weights * torch.log(weights + eps)).sum(dim=-1).mean()


def view_diversity_penalty(x_T):
    """Redundancy penalty over transformation outputs (data level).

    Takes the stack of transformed inputs (B, K, ...) and returns the mean absolute
    cosine similarity between different transformations' views. 0 means all views are
    orthogonal (maximally diverse), 1 means all transformations produce the same view.
    """
    B, K = x_T.shape[0], x_T.shape[1]
    if K < 2:
        return x_T.new_zeros(())
    v = x_T.reshape(B, K, -1)
    v = F.normalize(v, dim=-1)
    sim = torch.bmm(v, v.transpose(1, 2))                      # (B, K, K)
    eye = torch.eye(K, device=sim.device, dtype=sim.dtype).unsqueeze(0)
    off = sim - eye
    return off.abs().sum(dim=(1, 2)).div(K * (K - 1)).mean()


def select_top_transformations(weights, top_m):
    """Indices of the `top_m` highest-weighted transformations, sorted descending."""
    weights = weights.detach().reshape(-1)
    top_m = max(1, min(int(top_m), weights.numel()))
    return torch.argsort(weights, descending=True)[:top_m].tolist()
