# Usage:
#   python patch_sweep.py --dataset papilledema --eval-split val
#   python patch_sweep.py --dataset papilledema --eval-split test
#   python patch_sweep.py --dataset dr --eval-split val
#   python patch_sweep.py --dataset dr --eval-split test
#   python patch_sweep.py --dataset papilledema --eval-split val --seeds 42,7,13
# ----------------------------------------------------------------------

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import time
import argparse
import data_loader
from prp_pil import PRP_PIL
from sklearn.metrics import accuracy_score


def train_one(X_tr, y_tr, X_ev, y_ev, patch_size, stride, proj_dim=256, seed=42):
    """Train a P-RP-PIL model with a single patch size and stride,
    and evaluate it on the provided evaluation split (val or test)."""
    model = PRP_PIL(
        patch_size=patch_size,
        stride=stride,
        projection_dim=proj_dim,
        n_hidden=2048,
        activation='tanh',
        use_advanced_features=True,
        use_attention=True,
        use_color_hist=False,
        use_gradients=True,
        regularization=1e-3,
        random_state=seed,
        batch_size=200)
    t0 = time.time()
    model.fit(X_tr, y_tr)
    t = time.time() - t0
    acc = accuracy_score(y_ev, model.predict(X_ev))
    return acc, t


def load_dataset(dataset, img_size=(128, 128), max_per_class=None):
    if dataset == 'papilledema':
        return data_loader.load_papilledema_dataset(
            img_size=img_size, max_samples_per_class=max_per_class)

    if hasattr(data_loader, 'load_dr_dataset'):
        return data_loader.load_dr_dataset(
            img_size=img_size, max_samples_per_class=max_per_class)
    elif hasattr(data_loader, 'combine_datasets_smart'):
        return data_loader.combine_datasets_smart(
            img_size=img_size, max_samples_per_class=max_per_class)
    elif hasattr(data_loader, 'load_diabetic_retinopathy_binary'):
        return data_loader.load_diabetic_retinopathy_binary(
            img_size=img_size, max_samples_per_class=max_per_class,
            use_retino=False)
    raise AttributeError("No DR loader found in data_loader.py.")


def main(dataset='papilledema', eval_split='val', seeds=(42,)):
    print(f"\n=== Patch-size and stride sweep — {dataset} — "
          f"eval_split={eval_split} ===\n")

    X, y = load_dataset(dataset)
    if X is None:
        print(" Failed to load dataset."); return

    if dataset == 'papilledema':
        X_tr, X_va, X_te, y_tr, y_va, y_te, le = \
            data_loader.preprocess_medical_data(
                X, y, test_size=0.15, val_size=0.15, random_state=42)
    else:
        X_tr, X_va, X_te, y_tr, y_va, y_te, le = \
            data_loader.preprocess_medical_data_binary(
                X, y, test_size=0.15, val_size=0.15, random_state=42)

    if eval_split == 'val':
        X_ev, y_ev = X_va, y_va
    elif eval_split == 'test':
        X_ev, y_ev = X_te, y_te
    else:
        raise ValueError(eval_split)

    print(f"Train: {X_tr.shape[0]}  Val: {X_va.shape[0]}  "
          f"Test: {X_te.shape[0]}  (evaluating on: {eval_split}, "
          f"N={len(y_ev)})\n")

    patch_sizes = [4, 8, 12, 16]
    strides     = [1, 2, 4]

    rows = []
    for ps in patch_sizes:
        for st in strides:
            if st >= ps:
                continue
            print(f"  patch={ps:2d}  stride={st}  ...", end='', flush=True)
            accs, times = [], []
            try:
                for seed in seeds:
                    acc, t = train_one(X_tr, y_tr, X_ev, y_ev,
                                       ps, st, seed=seed)
                    accs.append(acc * 100)
                    times.append(t)
                accs = np.array(accs); times = np.array(times)
                std = accs.std(ddof=1) if len(accs) > 1 else 0.0
                rows.append({
                    'Patch size': ps,
                    'Stride': st,
                    'Accuracy mean (%)': round(accs.mean(), 2),
                    'Accuracy std (pp)': round(std, 2),
                    'Time mean (s)': round(times.mean(), 1),
                })
                print(f"  acc={accs.mean():.2f}±{std:.2f}%  "
                      f"time={times.mean():.1f}s")
            except Exception as e:
                print(f"  ✗ failed: {e}")
                rows.append({
                    'Patch size': ps, 'Stride': st,
                    'Accuracy mean (%)': None,
                    'Accuracy std (pp)': None,
                    'Time mean (s)': None,
                })

    df = pd.DataFrame(rows)
    suffix = '' if eval_split == 'val' else f'_{eval_split}'
    out_csv = (f'Table_S4_Pap_Sweep{suffix}.csv' if dataset == 'papilledema'
               else f'Table_S5_DR_Sweep{suffix}.csv')
    df.to_csv(out_csv, index=False)
    print(f"\n Saved: {out_csv}")
    print(df.to_string(index=False))

    if eval_split == 'val' and not df.empty and df['Accuracy mean (%)'].notna().any():
        best = df.loc[df['Accuracy mean (%)'].idxmax()]
        print(f"\n Validation-selected configuration: "
              f"patch={int(best['Patch size'])}, "
              f"stride={int(best['Stride'])}, "
              f"acc={best['Accuracy mean (%)']:.2f}% "
              f"(±{best['Accuracy std (pp)']:.2f} pp)")
        print(" → Set PRP_PIL(...) in per_class.py to this patch/stride and rerun once on test.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='papilledema',
                        choices=['papilledema', 'dr'])
    parser.add_argument('--eval-split', default='val',
                        choices=['val', 'test'])
    parser.add_argument('--seeds', default='42',
                        help='Comma-separated seeds, e.g. 42 or 42,7,13')
    args = parser.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(',') if s.strip())
    np.random.seed(42)
    main(args.dataset, args.eval_split, seeds)
