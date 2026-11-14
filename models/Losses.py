# Neural Transformation Learning for Anomaly Detection (NeuTraLAD) - a self-supervised method for anomaly detection
# Copyright (c) 2022 Robert Bosch GmbH
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .AdaptiveModule import weights_entropy, view_diversity_penalty

class DCL(nn.Module):
    def __init__(self,temperature=0.1):
        super(DCL, self).__init__()
        self.temp = temperature
    def forward(self,z,eval=False,weights=None):
        z = F.normalize(z, p=2, dim=-1)
        z_ori = z[:, 0]  # n,z
        z_trans = z[:, 1:]  # n,k-1, z
        batch_size, num_trans, z_dim = z.shape

        sim_matrix = torch.exp(torch.matmul(z, z.permute(0, 2, 1) / self.temp))  # n,k,k
        mask = (torch.ones_like(sim_matrix).to(z) - torch.eye(num_trans).unsqueeze(0).to(z)).bool()
        sim_matrix = sim_matrix.masked_select(mask).view(batch_size, num_trans, -1)
        trans_matrix = sim_matrix[:, 1:].sum(-1)  # n,k-1

        pos_sim = torch.exp(torch.sum(z_trans * z_ori.unsqueeze(1), -1) / self.temp) # n,k-1
        K = num_trans - 1
        scale = 1 / np.abs(K*np.log(1.0 / K))

        loss_tensor = (torch.log(trans_matrix) - torch.log(pos_sim)) * scale

        if weights is not None:
            # Scale weights so that mean weight across K is 1.0 (matching baseline loss scale)
            scaled_weights = weights * K if torch.allclose(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)), atol=1e-2) else weights
            loss_tensor = loss_tensor * scaled_weights

        if eval:
            score = loss_tensor.sum(1)
            return score
        else:
            loss = loss_tensor.sum(1)
            return loss

class AdaptiveDCL(DCL):
    """Deterministic Contrastive Loss with Adaptive Reliability Weighting (ARW).

    Extends the original DCL in three ways:

    1. Per-transformation divergence is exposed (used for reliability statistics,
       per-transformation AUROC and transformation pruning).
    2. The K transformation terms are combined with weights that are *detached* from
       the contrastive objective, so the weights are never optimised to minimise the
       loss itself (see models/AdaptiveModule.py for the failure mode this avoids).
    3. Weights come from the label-free `ReliabilityTracker` prior, optionally blended
       with the learnable per-sample scorer (adapt_mode='learned').

    Score scale is kept identical to the baseline: with uniform weights the adaptive
    loss equals the original DCL loss exactly (checked in tests).
    """

    def __init__(self, temperature=0.1, adapt_mode='reliability', num_trans=11,
                 tau_w=1.0, criterion='cv', momentum=0.9, weight_floor=0.0,
                 warmup_epochs=0, learn_blend=1.0, distill_coef=0.0,
                 entropy_coef=0.0, diversity_coef=0.0):
        super(AdaptiveDCL, self).__init__(temperature)
        from .AdaptiveModule import ReliabilityTracker

        assert adapt_mode in ('reliability', 'learned'), \
            f"adapt_mode must be 'reliability' or 'learned', got '{adapt_mode}'"

        self.adapt_mode = adapt_mode
        self.num_trans = num_trans
        self.warmup_epochs = int(warmup_epochs)
        self.learn_blend = float(learn_blend)
        self.distill_coef = float(distill_coef)
        self.entropy_coef = float(entropy_coef)
        self.diversity_coef = float(diversity_coef)
        self.tracker = ReliabilityTracker(num_trans=num_trans, momentum=momentum,
                                          criterion=criterion, tau=tau_w,
                                          weight_floor=weight_floor)
        self.last_info = {}

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def per_transform_loss(self, z):
        """Per-transformation DCL divergence, shape (B, K), identical maths to DCL.forward."""
        z = F.normalize(z, p=2, dim=-1)
        z_ori = z[:, 0]
        z_trans = z[:, 1:]
        batch_size, num_trans, z_dim = z.shape

        sim_matrix = torch.exp(torch.matmul(z, z.permute(0, 2, 1) / self.temp))
        mask = (torch.ones_like(sim_matrix).to(z) - torch.eye(num_trans).unsqueeze(0).to(z)).bool()
        sim_matrix = sim_matrix.masked_select(mask).view(batch_size, num_trans, -1)
        trans_matrix = sim_matrix[:, 1:].sum(-1)

        pos_sim = torch.exp(torch.sum(z_trans * z_ori.unsqueeze(1), -1) / self.temp)
        K = num_trans - 1
        scale = 1 / np.abs(K * np.log(1.0 / K))
        return (torch.log(trans_matrix) - torch.log(pos_sim)) * scale

    def _prior_weights(self, device, dtype):
        """Reliability weights as a (K,) tensor on the right device."""
        prior = self.tracker.weights().to(device=device, dtype=dtype)
        return prior

    def _combine(self, prior, learned):
        """Blend the reliability prior with per-sample learned weights.

        Returns either (K,) or (B, K). Learned weights are detached: the contrastive
        objective must never be allowed to optimise the weighting.
        """
        if learned is None or self.adapt_mode != 'learned':
            return prior
        learned = learned.detach()
        if self.learn_blend >= 1.0:
            return learned
        return (1.0 - self.learn_blend) * prior.unsqueeze(0) + self.learn_blend * learned

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #
    def forward(self, z, eval=False, weights=None, diversity=None, epoch=None):
        loss_tensor = self.per_transform_loss(z)          # (B, K)
        K = loss_tensor.shape[1]
        device, dtype = loss_tensor.device, loss_tensor.dtype

        warmup = epoch is not None and epoch <= self.warmup_epochs

        if warmup:
            prior = torch.full((K,), 1.0 / K, device=device, dtype=dtype)
            if not eval:
                # still accumulate statistics so the prior is ready after warm-up
                self.tracker.update(loss_tensor)
        else:
            prior = self._prior_weights(device, dtype)
            if not eval:
                self.tracker.update(loss_tensor)

        w_used = self._combine(prior, weights)
        weighted = (K * w_used * loss_tensor).sum(1)

        # diagnostics (detached, cheap, used for logging / pruning / plotting)
        info = {
            'weights': prior.detach().clone(),
            'per_transform_loss': loss_tensor.mean(0).detach(),
            'warmup': bool(warmup),
        }
        if weights is not None and self.adapt_mode == 'learned':
            info['learned_weights'] = weights.detach().mean(0)

        if eval:
            self.last_info = info
            return weighted

        loss = weighted

        # --- regularisers (only meaningful when a learned scorer is present) ---
        if self.distill_coef > 0.0 and weights is not None and not warmup:
            # anchor the learned per-sample weights to the reliability prior
            anchor = prior.unsqueeze(0).expand_as(weights)
            loss = loss + self.distill_coef * K * (weights - anchor).abs().mean(1)

        if self.entropy_coef > 0.0 and weights is not None and not warmup:
            # keep the learned weighting from collapsing onto a single transformation
            entropy = weights_entropy(weights)
            loss = loss + self.entropy_coef * K * (-entropy)

        if self.diversity_coef > 0.0 and diversity is not None:
            loss = loss + self.diversity_coef * diversity

        info['entropy'] = weights_entropy(w_used).detach()
        self.last_info = info
        return loss

    def anomaly_score(self, z, weights=None, keep=None):
        """Anomaly score, optionally restricted to a subset of transformations.

        `keep` is a list of transformation indices (0-based over the K transformations,
        the anchor is always used). Weights are renormalised over the kept subset so the
        score keeps the same scale as the full-K score.
        """
        loss_tensor = self.per_transform_loss(z)          # (B, K)
        K = loss_tensor.shape[1]
        w = self._prior_weights(loss_tensor.device, loss_tensor.dtype)
        if weights is not None and self.adapt_mode == 'learned':
            w = weights.detach()

        if keep is not None:
            keep = list(keep)
            loss_tensor = loss_tensor[:, keep]
            w = w[..., keep]
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-8)
            K = len(keep)

        return (K * w * loss_tensor).sum(1)


class EucDCL(nn.Module):
    def __init__(self, temperature=1):
        super().__init__()
        self.temp = temperature

    def forward(self, z, eval=False):

        batch_size, num_trans, z_dim = z.shape
        sim_matrix = -torch.cdist(z,z)

        sim_matrix = torch.exp(sim_matrix / self.temp)  # n,k,k
        mask = (torch.ones_like(sim_matrix).to(z) - torch.eye(num_trans).unsqueeze(0).to(z)).bool()
        sim_matrix = sim_matrix.masked_select(mask).view(batch_size, num_trans, -1)
        sim_matrix = sim_matrix+1e-8
        trans_matrix = sim_matrix[:, 1:].sum(-1)  # n,k-1
        pos_sim = sim_matrix[:, 1:, 0]

        K = num_trans - 1
        scale = 1 / np.abs(K*np.log(1.0 / K))
        score = (-torch.log(pos_sim) + torch.log(trans_matrix)) * scale
        if eval:
            score = score.sum(1)
            return score
        else:
            loss = score.sum(1)
            return loss


def build_loss(config):
    """Instantiate the right loss module for a Configuration object/dict.

    Baseline configs keep the original DCL untouched; adaptive configs get AdaptiveDCL
    with the reliability/scorer hyper-parameters read from the config.
    """
    raw_get = config.get if hasattr(config, 'get') else lambda k, d=None: config.get(k, d)

    def get(key, default):
        value = raw_get(key, default)
        return default if value is None else value

    adaptive = bool(get('adaptive', False))
    temperature = get('loss_temp', 0.1)

    if not adaptive:
        return DCL(temperature=temperature)

    return AdaptiveDCL(
        temperature=temperature,
        adapt_mode=get('adapt_mode', 'learned'),
        num_trans=int(get('num_trans', 11)),
        tau_w=float(get('tau_w', 1.0)),
        criterion=get('rel_criterion', 'cv'),
        momentum=float(get('rel_momentum', 0.9)),
        weight_floor=float(get('weight_floor', 0.0)),
        warmup_epochs=int(get('warmup_epochs', 0)),
        learn_blend=float(get('learn_blend', 1.0)),
        distill_coef=float(get('distill_coef', 0.0)),
        entropy_coef=float(get('entropy_coef', 0.0)),
        diversity_coef=float(get('diversity_coef', 0.0)),
    )

