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

import time
import torch
from sklearn.metrics import roc_auc_score,average_precision_score
import numpy as np
from utils import compute_pre_recall_f1,format_time
class NeutralAD_trainer:

    def __init__(self, model, loss_function,device='cpu'):

        self.loss_fun = loss_function
        if isinstance(self.loss_fun, torch.nn.Module):
            self.loss_fun = self.loss_fun.to(device)
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.last_epoch_weights = None
        self.last_epoch_info = {}
        self.weight_history = []

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _is_adaptive(self):
        return bool(getattr(self.model, 'adaptive', False))

    def _needs_learned_weights(self):
        return getattr(self.model, 'scorer', None) is not None

    def _diversity_coefficient(self):
        return float(getattr(self.loss_fun, 'diversity_coef', 0.0) or 0.0)

    def _call_loss(self, z, weights, views, epoch, eval=False):
        """Call the loss function with the arguments it actually understands."""
        kwargs = {}
        if weights is not None:
            kwargs['weights'] = weights
        if views is not None and self._diversity_coefficient() > 0.0 and not eval:
            from models.AdaptiveModule import view_diversity_penalty
            kwargs['diversity'] = view_diversity_penalty(views)
        if epoch is not None and isinstance(self.loss_fun, torch.nn.Module) \
                and hasattr(self.loss_fun, 'tracker'):
            kwargs['epoch'] = epoch
        return self.loss_fun(z, **kwargs) if not eval else self.loss_fun(z, eval=True, **kwargs)

    def _train(self,train_loader, optimizer, epoch=None):

        self.model.train()

        loss_all = 0
        batch_weights = []
        need_w = self._needs_learned_weights()
        need_v = self._diversity_coefficient() > 0.0

        for data in train_loader:
            try:
                samples, _ = data
            except:
                samples = data

            weights, views = None, None
            if self._is_adaptive() or need_v:
                parts = self.model.forward_parts(samples, need_weights=need_w, need_views=need_v)
                z = parts['z']
                weights = parts.get('weights')
                views = parts.get('views')
                if weights is not None:
                    batch_weights.append(weights.mean(dim=0).detach().cpu())
            else:
                z = self.model(samples)

            loss = self._call_loss(z, weights, views, epoch)

            loss_mean = loss.mean()
            optimizer.zero_grad()
            loss_mean.backward()
            optimizer.step()

            loss_all += loss.sum()

        info = getattr(self.loss_fun, 'last_info', {}) or {}
        self.last_epoch_info = {k: (v.detach().cpu() if torch.is_tensor(v) else v)
                                for k, v in info.items()}

        if len(batch_weights) > 0:
            self.last_epoch_weights = torch.stack(batch_weights).mean(dim=0)
        elif 'weights' in info and torch.is_tensor(info['weights']):
            # reliability mode: report the current prior so weight tracking still works
            self.last_epoch_weights = info['weights'].detach().cpu()
        else:
            self.last_epoch_weights = None

        if self.last_epoch_weights is not None and self._is_adaptive():
            self.weight_history.append(self.last_epoch_weights.tolist())

        return loss_all.item()/len(train_loader.dataset)


    def detect_outliers(self, loader, cls, keep=None):
        """Anomaly scores for a loader. `keep` restricts scoring to a subset of the K
        transformations (used for the transformation-pruning analysis)."""
        model = self.model
        model.eval()

        loss_in = 0
        loss_out = 0
        target_all = []
        score_all = []
        for data in loader:
            with torch.no_grad():
                try:
                    samples, labels = data
                except:
                    samples = data
                    labels = data.y!=cls
                if self._is_adaptive():
                    parts = model.forward_parts(samples, need_weights=self._needs_learned_weights())
                    z, weights = parts['z'], parts.get('weights')
                    if keep is not None and hasattr(self.loss_fun, 'anomaly_score'):
                        score = self.loss_fun.anomaly_score(z, weights=weights, keep=keep)
                    elif weights is not None:
                        score = self.loss_fun(z, eval=True, weights=weights)
                    else:
                        score = self.loss_fun(z, eval=True)
                else:
                    z = model(samples)
                    score = self.loss_fun(z,eval=True)
                loss_in += score[labels == 0].sum()
                loss_out += score[labels == 1].sum()
                target_all.append(labels)
                score_all.append(score)

        try:
            score_all = np.concatenate(score_all)
        except:
            score_all = torch.cat(score_all).cpu().numpy()
        target_all = np.concatenate(target_all)
        auc = roc_auc_score(target_all, score_all)
        f1 = compute_pre_recall_f1(target_all,score_all)
        ap = average_precision_score(target_all, score_all)
        return auc, ap,f1,loss_in.item() / (target_all == 0).sum(), loss_out.item() / (target_all == 1).sum(),score_all,target_all


    def per_transform_scores(self, loader):
        """Per-transformation divergence for every sample in `loader`.

        Returns:
            losses: np.ndarray of shape (N, K) -- divergence of each transformation
            labels: np.ndarray of shape (N,)
        Requires an AdaptiveDCL loss (it exposes `per_transform_loss`).
        """
        if not hasattr(self.loss_fun, 'per_transform_loss'):
            raise TypeError("per_transform_scores requires an AdaptiveDCL loss function")

        was_training = self.model.training
        self.model.eval()
        losses, targets = [], []
        for data in loader:
            with torch.no_grad():
                try:
                    samples, labels = data
                except Exception:
                    samples = data
                    labels = torch.zeros(samples.shape[0])
                parts = self.model.forward_parts(samples, need_weights=False)
                losses.append(self.loss_fun.per_transform_loss(parts['z']).cpu().numpy())
                targets.append(np.asarray(labels))
        if was_training:
            self.model.train()
        return np.concatenate(losses, 0), np.concatenate(targets, 0)

    def train(self, train_loader,cls = None,max_epochs=100, optimizer=None, scheduler=None,
              validation_loader=None, test_loader=None, early_stopping=None, logger=None, log_every=2):

        early_stopper = early_stopping() if early_stopping is not None else None

        val_loss = None
        valin_loss, valout_loss = None, None
        val_auc, val_f1, val_ap = -1, -1, -1
        test_auc, test_f1, test_ap, test_score = None, None, None, None
        score,target = None,None

        self.weight_history = []
        time_per_epoch = []

        for epoch in range(1, max_epochs+1):

            start = time.time()
            train_loss = self._train(train_loader, optimizer, epoch=epoch)
            end = time.time() - start
            time_per_epoch.append(end)

            if scheduler is not None:
                scheduler.step()

            if test_loader is not None:
                test_auc, test_ap,test_f1, testin_loss,testout_loss,score,target = self.detect_outliers(test_loader,cls)

            if validation_loader is not None:
                val_auc, val_ap,val_f1, valin_loss,valout_loss,_,_ = self.detect_outliers(validation_loader,cls)
                if epoch>5:
                    if early_stopper is not None and early_stopper.stop(epoch, valin_loss, val_auc, testin_loss, test_auc, test_ap,test_f1,
                                                                        train_loss,score,target):
                        break

            if epoch % log_every == 0 or epoch == 1:
                msg = f'Epoch: {epoch}, TR loss: {train_loss}, VAL loss: {valin_loss,valout_loss}, VL auc: {val_auc} VL ap: {val_ap} VL f1: {val_f1} '
                if getattr(self.model, 'adaptive', False) and self.last_epoch_weights is not None:
                    weights_str = " | ".join([f"T{i+1}:{w:.3f}" for i, w in enumerate(self.last_epoch_weights)])
                    msg += f'\n  Adaptive Weights: [{weights_str}]'

                if logger is not None:
                    logger.log(msg)
                    print(msg)
                else:
                    print(msg)

        if early_stopper is not None and early_stopper.best_epoch != -1:
            train_loss, val_loss, val_auc, test_loss, test_auc, test_ap, test_f1, best_epoch,score,target \
                = early_stopper.get_best_vl_metrics()
            msg = f'Stopping at epoch {best_epoch}, TR loss: {train_loss}, VAL loss: {val_loss}, VAL auc: {val_auc} ,' \
                f'TS loss: {test_loss}, TS auc: {test_auc} TS ap: {test_ap} TS f1: {test_f1}'
            if logger is not None:
                logger.log(msg)
                print(msg)
            else:
                print(msg)
        else:
            val_loss = valin_loss if valin_loss is not None else train_loss

        time_per_epoch = torch.tensor(time_per_epoch)
        avg_time_per_epoch = float(time_per_epoch.mean())
        elapsed = format_time(avg_time_per_epoch)

        return val_loss, val_auc, test_auc, test_ap,test_f1,score,target