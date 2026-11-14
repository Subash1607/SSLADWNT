"""Run one (config, dataset, seed) experiment over all classes and dump rich JSON.

Why a separate runner
---------------------
`Launch_Exps.py` reproduces the original paper pipeline but reports only AUROC/AP/F1 and
selects the reported epoch by training loss. For the adaptive-transformation study we
also need: the learned transformation weights, per-transformation AUROC, a pruning curve
over K, and a fixed evaluation protocol. This runner keeps the original training code
(Config -> runExperiment-style construction -> NeutralAD_trainer) and adds that
instrumentation, writing one JSON file per (tag, class, seed) so a Colab session can be
resumed after a disconnect.

Evaluation protocol
-------------------
Metrics are computed on the final model of the fixed 100-epoch schedule
(`metrics.auroc/ap/f1`). The epoch selected by the early stopper (lowest training loss)
is also recorded as `metrics.*_selected_epoch` for comparison with the original
pipeline. No test-set information is used to pick the epoch.

Usage
-----
    python -m experiments.run_experiment \
        --config-file config_files/config_natops_adaptive_gpu.yml \
        --dataset-name natops --tag arw_cv --seed 41 \
        --set adapt_mode=reliability rel_criterion=cv \
        --out-dir RESULTS/runs

    # quick smoke run (2 epochs, one class)
    python -m experiments.run_experiment --config-file config_files/config_natops.yml \
        --dataset-name natops --tag baseline --seed 41 --classes 0 --epochs 2
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from config.base import Config, Grid
from experiments.aggregate import compute_pre_recall_f1
from loader.LoadData import load_data
from models.Losses import build_loss
from models.NeutralAD_trainer import NeutralAD_trainer


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def parse_value(text):
    """Parse a CLI override value into bool/int/float/str/None."""
    low = text.lower()
    if low in ('true', 'yes'):
        return True
    if low in ('false', 'no'):
        return False
    if low in ('none', 'null'):
        return None
    try:
        if '.' in text or 'e' in low:
            return float(text)
        return int(text)
    except ValueError:
        return text


def apply_overrides(config_dict, overrides):
    for item in overrides or []:
        if '=' not in item:
            raise ValueError(f"Override '{item}' must look like key=value")
        key, value = item.split('=', 1)
        config_dict[key.strip()] = parse_value(value.strip())
    return config_dict


def resolve_device(requested):
    if requested in (None, 'auto'):
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return requested


def seed_everything(seed):
    import random
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def safe_auroc(labels, scores):
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return float('nan')
    return float(roc_auc_score(labels, scores))


def safe_ap(labels, scores):
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return float('nan')
    return float(average_precision_score(labels, scores))


def build_loaders(dataset, config):
    """Mirror the loader construction of evaluation/Experiments.py."""
    train_data, val_data, test_data = dataset
    try:
        batch_size = int(config['batch_size'])
    except Exception:
        batch_size = max(1, int(len(train_data) / 4))
    if batch_size < 2:
        batch_size = 2

    drop = len(train_data) > batch_size
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, drop_last=drop)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False,
                            drop_last=False) if len(val_data) else None
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False,
                             drop_last=False) if len(test_data) else None
    return train_loader, val_loader, test_loader


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def run_class(config_dict, dataset_name, cls, seed, out_path, epochs=None,
              log_every=100, eval_every=0):
    """Train and evaluate one (class, seed) and return the result dict.

    ``eval_every=0`` (default) trains the full schedule and evaluates only the final
    model -- the fixed protocol used for the reported numbers. It is much faster
    because the per-epoch test/validation passes dominate the cost on small datasets.
    ``eval_every=1`` also evaluates every epoch, which additionally fills in the
    ``*_selected_epoch`` metrics (the original fixed-K pipeline's protocol).
    """
    cfg = dict(config_dict)
    cfg['dataset'] = dataset_name
    if epochs is not None:
        cfg['training_epochs'] = int(epochs)
    cfg['device'] = resolve_device(cfg.get('device'))

    model_config = Config(**cfg)
    seed_everything(seed)

    dataset = load_data(model_config.dataset_name, cls, 'normal')
    train_loader, val_loader, test_loader = build_loaders(dataset, model_config)

    x_dim = model_config['x_dim'] if 'x_dim' in model_config else dataset[0].dim_features
    model = model_config.model(model_config.network(), x_dim, config=model_config)
    optimizer = model_config.optimizer(model.parameters(),
                                       lr=model_config['learning_rate'],
                                       weight_decay=model_config['l2'])
    scheduler = model_config.scheduler(optimizer) if model_config.scheduler is not None else None
    loss_fn = build_loss(model_config)
    trainer = NeutralAD_trainer(model, loss_function=loss_fn, device=model_config['device'])

    record_history = eval_every and eval_every > 0
    start = time.time()
    (val_loss, val_auc, sel_auc, sel_ap, sel_f1, sel_scores, sel_labels) = trainer.train(
        train_loader=train_loader,
        cls=cls,
        max_epochs=model_config['training_epochs'],
        optimizer=optimizer,
        scheduler=scheduler,
        validation_loader=val_loader if record_history else None,
        test_loader=test_loader if record_history else None,
        early_stopping=model_config.early_stopper if record_history else None,
        logger=None,
        log_every=log_every if record_history else model_config['training_epochs'] + 1,
    )
    train_time = time.time() - start

    # ---- fixed-protocol evaluation: final model, no epoch selection ----
    auc, ap, f1, loss_in, loss_out, scores, labels = trainer.detect_outliers(test_loader, cls)

    result = {
        'meta': {
            'tag': os.path.basename(out_path).split('__')[0],
            'dataset': dataset_name,
            'class': int(cls),
            'seed': int(seed),
            'device': model_config['device'],
            'epochs': int(model_config['training_epochs']),
            'eval_every': int(eval_every or 0),
            'num_params': count_parameters(model),
            'train_time_sec': round(train_time, 2),
            'n_train': int(len(dataset[0])),
            'n_test': int(len(dataset[2])),
        },
        'metrics': {
            'auroc': float(auc),
            'ap': float(ap),
            'f1': float(f1),
            'auroc_selected_epoch': float(sel_auc) if sel_auc is not None else None,
            'ap_selected_epoch': float(sel_ap) if sel_ap is not None else None,
            'f1_selected_epoch': float(sel_f1) if sel_f1 is not None else None,
            'mean_score_normal': float(loss_in),
            'mean_score_anomaly': float(loss_out),
        },
        'config': {k: cfg[k] for k in sorted(cfg)
                   if isinstance(cfg[k], (int, float, str, bool, type(None)))},
        'adaptive': None,
    }

    # ---- adaptive diagnostics ----
    if getattr(model, 'adaptive', False) and hasattr(loss_fn, 'per_transform_loss'):
        per_transform_loss, targets = trainer.per_transform_scores(test_loader)
        per_transform_auroc = [safe_auroc(targets, per_transform_loss[:, k])
                               for k in range(per_transform_loss.shape[1])]
        weights = loss_fn.tracker.weights().detach().cpu().numpy()

        order = np.argsort(-weights).tolist()
        pruning = {'m': [], 'auroc': [], 'ap': [], 'f1': [], 'keep': []}
        for m in range(1, per_transform_loss.shape[1] + 1):
            keep = order[:m]
            w = weights[keep] / weights[keep].sum()
            subset_scores = (m * w * per_transform_loss[:, keep]).sum(1)
            pruning['m'].append(m)
            pruning['keep'].append([int(k) for k in keep])
            pruning['auroc'].append(safe_auroc(targets, subset_scores))
            pruning['ap'].append(safe_ap(targets, subset_scores))
            pruning['f1'].append(float(compute_pre_recall_f1(targets, subset_scores)))

        entropy = float(-(weights * np.log(weights + 1e-12)).sum())
        uniform = 1.0 / len(weights)
        result['adaptive'] = {
            'adapt_mode': getattr(model, 'adapt_mode', None),
            'criterion': getattr(getattr(loss_fn, 'tracker', None), 'criterion', None),
            'weights': [float(w) for w in weights],
            'weight_entropy': entropy,
            'max_possible_entropy': float(np.log(len(weights))),
            'effective_k': int(np.sum(weights > uniform / 2.0)),
            'per_transform_auroc': per_transform_auroc,
            'per_transform_loss_mean': [float(v) for v in per_transform_loss.mean(0)],
            'pruning': pruning,
            'best_single_transform': {
                'index': int(np.nanargmax(per_transform_auroc)),
                'auroc': float(np.nanmax(per_transform_auroc)),
            },
            'uniform_weights': uniform,
        }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as fp:
        json.dump(result, fp, indent=2)
    return result


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    parser = argparse.ArgumentParser(description="Run an instrumented NeuTraL-AD experiment")
    parser.add_argument('--config-file', required=True)
    parser.add_argument('--dataset-name', default='natops')
    parser.add_argument('--tag', required=True, help='Name of this run family, e.g. baseline or arw_cv')
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--classes', type=int, nargs='+', default=None,
                        help='Normal classes to run (default: all classes of the dataset)')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'],
                        help="Override the config device ('auto' picks cuda when available)")
    parser.add_argument('--epochs', type=int, default=None, help='Override training_epochs')
    parser.add_argument('--set', dest='overrides', nargs='*', default=None,
                        help='Config overrides as key=value pairs')
    parser.add_argument('--eval-every', type=int, default=0,
                        help='0 = evaluate the final model only (default, fast); '
                             '1 = also evaluate every epoch to record *_selected_epoch')
    parser.add_argument('--out-dir', default='RESULTS/runs')
    parser.add_argument('--force', action='store_true', help='Re-run even if results exist')
    args = parser.parse_args(argv)

    grid = Grid(args.config_file, args.dataset_name)
    config_dict = dict(grid[0])
    config_dict['device'] = args.device
    apply_overrides(config_dict, args.overrides)

    num_classes = Config.datasets[args.dataset_name].num_cls
    classes = args.classes if args.classes is not None else list(range(num_classes))

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[run_experiment] tag={args.tag} dataset={args.dataset_name} seed={args.seed} "
          f"classes={classes} device={resolve_device(args.device)}")
    overrides = {k: v for k, v in config_dict.items()
                 if isinstance(v, (int, float, str, bool, type(None)))}
    printable = {k: overrides[k] for k in
                 ('adaptive', 'adapt_mode', 'rel_criterion', 'tau_w', 'weight_floor',
                  'diversity_coef', 'num_trans', 'training_epochs')
                 if k in overrides}
    print(f"[run_experiment] config: {printable}")

    rows = []
    for cls in classes:
        out_path = os.path.join(args.out_dir, f'{args.tag}__c{cls}__s{args.seed}.json')
        if os.path.exists(out_path) and not args.force:
            with open(out_path) as fp:
                result = json.load(fp)
            print(f"  class {cls}: cached ({result['metrics']['auroc']:.4f})")
        else:
            result = run_class(config_dict, args.dataset_name, cls, args.seed, out_path,
                               epochs=args.epochs, eval_every=args.eval_every)
            m = result['metrics']
            extra = ''
            if result['adaptive']:
                extra = (f" | effective_k={result['adaptive']['effective_k']}"
                         f" H={result['adaptive']['weight_entropy']:.3f}")
            print(f"  class {cls}: AUROC={m['auroc']:.4f} AP={m['ap']:.4f} "
                  f"F1={m['f1']:.4f}{extra}")
        rows.append(result)

    aurocs = [r['metrics']['auroc'] for r in rows]
    print(f"[run_experiment] {args.tag}: mean AUROC={np.mean(aurocs):.4f} "
          f"std={np.std(aurocs):.4f} over {len(rows)} classes")
    return rows


if __name__ == '__main__':
    main(sys.argv[1:])
