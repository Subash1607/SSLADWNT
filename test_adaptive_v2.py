"""Tests for the ARW (Adaptive Reliability Weighting) extension.

Runs as a plain script (like the other test_*.py files in this repo) and is also
pytest-compatible:

    python test_adaptive_v2.py
    pytest test_adaptive_v2.py -q
"""

import os

import numpy as np
import torch

from config.base import Config
from loader.LoadData import load_data
from models.AdaptiveModule import (ReliabilityTracker, TransformationScorer,
                                   select_top_transformations, view_diversity_penalty,
                                   weights_entropy)
from models.Losses import AdaptiveDCL, DCL, build_loss
from models.NeutralAD import SeqNeutralAD
from models.NeutralAD_trainer import NeutralAD_trainer

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'DATA')


def _toy_config(adaptive=True, adapt_mode='reliability', num_trans=4, **extra):
    cfg = dict(
        model='seqNTL', trainer='NTL', network='seqNTL', dataset='natops',
        device='cpu', x_length=51, learning_rate=1e-3, training_epochs=1,
        latent_dim=8, enc_hdim=8, enc_nlayers=1, num_trans=num_trans,
        trans_nlayers=1, trans_type='mul', loss='DCL', enc_bias=False,
        batch_norm=False, loss_temp=0.1, l2=0.0, optimizer='Adam',
        scheduler=None, early_stopper=None, shuffle=True, num_repeat=1,
        adaptive=adaptive, adapt_mode=adapt_mode,
    )
    cfg.update(extra)
    return cfg


def _build_model(cfg, x_dim=24):
    """Build a SeqNeutralAD the same way evaluation/Experiments.py does."""
    config = Config(**cfg)
    return config.model(config.network(), x_dim, config=config), config


# --------------------------------------------------------------------------- #
# ReliabilityTracker
# --------------------------------------------------------------------------- #
def test_tracker_starts_uniform():
    tracker = ReliabilityTracker(num_trans=5)
    w = tracker.weights()
    assert torch.allclose(w, torch.full((5,), 0.2), atol=1e-7), w


def test_tracker_weights_are_normalised_and_floored():
    tracker = ReliabilityTracker(num_trans=6, weight_floor=0.1)
    tracker.update(torch.rand(32, 6) * 3.0)
    w = tracker.weights()
    assert abs(float(w.sum()) - 1.0) < 1e-6
    assert float(w.min()) >= 0.1 / 6 - 1e-7
    assert float(w.max()) <= 1.0


def test_tracker_prefers_high_variability_transformation():
    """ARW must up-weight the transformation whose loss varies across normal samples."""
    tracker = ReliabilityTracker(num_trans=3, criterion='cv', momentum=0.0)
    # transformation 1 has the largest relative spread
    loss = torch.tensor([[1.0, 1.0, 1.0]] * 64)
    loss[:, 1] = torch.linspace(0.2, 5.0, 64)
    tracker.update(loss)
    w = tracker.weights()
    assert int(torch.argmax(w)) == 1, w
    assert float(w[1]) > 0.5, w


def test_tracker_criteria_differ():
    mean = torch.tensor([1.0, 4.0])
    sq = torch.tensor([1.0, 16.5])
    cv = ReliabilityTracker(2, criterion='cv')
    cv.mean.copy_(mean); cv.sq_mean.copy_(sq)
    std = ReliabilityTracker(2, criterion='std')
    std.mean.copy_(mean); std.sq_mean.copy_(sq)
    # cv normalises away scale, std does not
    assert ReliabilityTracker(2, criterion='cv').statistics().shape == (2,)
    assert float(cv.statistics()[0]) < float(cv.statistics()[1])
    assert float(std.statistics()[1]) > float(cv.statistics()[1])


# --------------------------------------------------------------------------- #
# AdaptiveDCL equivalence with the original DCL
# --------------------------------------------------------------------------- #
def test_uniform_weights_reproduce_dcl_loss():
    torch.manual_seed(0)
    z = torch.randn(6, 5, 8)  # batch 6, anchor + 4 transformations
    dcl = DCL(temperature=0.1)
    adaptive = AdaptiveDCL(temperature=0.1, num_trans=4, warmup_epochs=10)
    # epoch inside warm-up => uniform weights and statistics accumulation only
    a = adaptive(z, epoch=0)
    b = dcl(z)
    assert torch.allclose(a, b, atol=1e-6), (a, b)


def test_uniform_weights_reproduce_dcl_eval_score():
    torch.manual_seed(1)
    z = torch.randn(6, 5, 8)
    dcl = DCL(temperature=0.1)
    adaptive = AdaptiveDCL(temperature=0.1, num_trans=4, warmup_epochs=10)
    assert torch.allclose(adaptive(z, eval=True, epoch=0), dcl(z, eval=True), atol=1e-6)


def test_weights_are_detached_from_the_contrastive_objective():
    """The DCL term must not push gradients into the learned weights."""
    torch.manual_seed(2)
    model, _ = _build_model(_toy_config(adapt_mode='learned', num_trans=4))
    loss_fn = AdaptiveDCL(temperature=0.1, num_trans=4, adapt_mode='learned',
                          distill_coef=0.0, entropy_coef=0.0)
    x = torch.randn(4, 24, 51)
    parts = model.forward_parts(x, need_weights=True)
    loss = loss_fn(parts['z'], weights=parts['weights'], epoch=100)
    loss.mean().backward()
    grads = [p.grad for p in model.scorer.parameters()]
    assert all(g is None or float(g.abs().max()) == 0.0 for g in grads), \
        'scorer received gradient from the contrastive term'


def test_distillation_gives_the_scorer_a_target():
    torch.manual_seed(3)
    model, _ = _build_model(_toy_config(adapt_mode='learned', num_trans=4))
    loss_fn = AdaptiveDCL(temperature=0.1, num_trans=4, adapt_mode='learned',
                          distill_coef=1.0)
    x = torch.randn(4, 24, 51)
    parts = model.forward_parts(x, need_weights=True)
    loss = loss_fn(parts['z'], weights=parts['weights'], epoch=100)
    loss.mean().backward()
    total = sum(float(p.grad.abs().sum()) for p in model.scorer.parameters()
                if p.grad is not None)
    assert total > 0.0, 'distillation term produced no gradient for the scorer'


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def test_view_diversity_penalty_range():
    x = torch.randn(2, 4, 51, 24)
    same = x[:, :1].repeat(1, 4, 1, 1)
    assert abs(float(view_diversity_penalty(same)) - 1.0) < 1e-4
    assert float(view_diversity_penalty(x)) < 1.0


def test_weights_entropy_bounds():
    uniform = torch.full((8,), 1 / 8)
    assert abs(float(weights_entropy(uniform)) - np.log(8)) < 1e-5
    peaked = torch.tensor([1.0, 0, 0, 0])
    assert float(weights_entropy(peaked)) < 1e-3


def test_select_top_transformations():
    w = torch.tensor([0.1, 0.5, 0.2, 0.2])
    assert select_top_transformations(w, 2) == [1, 2]


# --------------------------------------------------------------------------- #
# integration
# --------------------------------------------------------------------------- #
def test_end_to_end_reliability_training():
    if not os.path.exists(os.path.join(DATA_DIR, 'natops', 'train_array.npy')):
        print('  (skipped: NATOPS data not found)')
        return
    cfg = _toy_config(training_epochs=3, adapt_mode='reliability', weight_floor=0.05,
                      warmup_epochs=1, num_trans=4, rel_criterion='cv')
    config = Config(**cfg)
    train_data, _, test_data = load_data(config.dataset_name, 0, 'normal')

    from torch.utils.data import DataLoader
    bs = max(2, int(len(train_data) / 4))
    train_loader = DataLoader(train_data, batch_size=bs, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_data, batch_size=bs, shuffle=False)

    model = config.model(config.network(), 24, config=config)
    loss_fn = build_loss(config)
    assert isinstance(loss_fn, AdaptiveDCL)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = NeutralAD_trainer(model, loss_function=loss_fn, device='cpu')
    trainer.train(train_loader=train_loader, cls=0, max_epochs=3, optimizer=optimizer,
                  validation_loader=None, test_loader=test_loader, early_stopping=None,
                  logger=None, log_every=1000)

    w = loss_fn.tracker.weights()
    assert abs(float(w.sum()) - 1.0) < 1e-6
    assert torch.isfinite(w).all()
    assert len(trainer.weight_history) == 3

    auc, ap, f1, *_ = trainer.detect_outliers(test_loader, 0)
    assert np.isfinite(auc) and 0.0 <= auc <= 1.0

    # pruning path must also work
    order = select_top_transformations(w, 2)
    auc2, *_ = trainer.detect_outliers(test_loader, 0, keep=order)
    assert np.isfinite(auc2)

    per_t, targets = trainer.per_transform_scores(test_loader)
    assert per_t.shape[1] == 4 and per_t.shape[0] == targets.shape[0]


def test_build_loss_selects_the_right_class():
    assert isinstance(build_loss(_toy_config(adaptive=False)), DCL)
    assert not isinstance(build_loss(_toy_config(adaptive=False)), AdaptiveDCL)
    assert isinstance(build_loss(_toy_config(adaptive=True)), AdaptiveDCL)


if __name__ == '__main__':
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print(f'PASS {name}')
            except Exception as exc:
                failures += 1
                print(f'FAIL {name}: {type(exc).__name__}: {exc}')
                import traceback
                traceback.print_exc()
    print(f'\n{failures} failure(s)')
    raise SystemExit(1 if failures else 0)
