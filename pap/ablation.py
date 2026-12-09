# Usage:
#   python ablation.py --dataset papilledema --eval-split val
#   python ablation.py --dataset papilledema --eval-split test
#   python ablation.py --dataset dr --eval-split val
#   python ablation.py --dataset dr --eval-split test
#   python ablation.py --dataset papilledema --eval-split val --seeds 42,7,13
# ----------------------------------------------------------------------

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import time
import argparse
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import accuracy_score
import data_loader
from prp_pil import PRP_PIL


def production_config(dataset):
    if dataset == 'papilledema':
        return dict(
            patch_size=8, stride=2, projection_dim=256,
            use_multi_scale=False,
            patch_sizes=[4, 8, 12], strides=[2, 4, 6],
            projection_dims=[128, 256, 384],
            use_attention=True, use_random_projection=True, use_pca=True,
            use_gabor=False, use_rff=False,
            use_binary_hashing=False, use_graph_laplacian=False,
            use_advanced_features=True, use_gradients=True,
            use_color_hist=False,
            n_hidden=2048, activation='tanh',
            regularization=1e-3, random_state=42, batch_size=200,
        )
    else:  # dr
        # NOTE: stride corrected to 3 to match per_class.py / Section IV-A
        return dict(
            patch_size=6, stride=3, projection_dim=256,
            use_multi_scale=False,
            patch_sizes=[4, 6, 8], strides=[1, 2, 3],
            projection_dims=[128, 256, 384],
            use_attention=True, use_random_projection=True, use_pca=True,
            use_gabor=False, use_rff=False,
            use_binary_hashing=False, use_graph_laplacian=False,
            use_advanced_features=True, use_gradients=True,
            use_color_hist=False,
            n_hidden=2048, activation='tanh',
            regularization=1e-5, random_state=42, batch_size=200,
        )


def load_and_split(dataset):
    if dataset == 'papilledema':
        X, y = data_loader.load_papilledema_dataset(
            img_size=(128, 128), max_samples_per_class=None)
        return data_loader.preprocess_medical_data(
            X, y, test_size=0.15, val_size=0.15, random_state=42)
    else:
        return data_loader.load_diabetic_retinopathy_binary(
            img_size=(128, 128), max_samples_per_class=None,
            use_retino=False)


PAP_ROWS = [
    ('Full P-RP-PIL',                     None, None),
    ('with multi-scale patches',         'use_multi_scale', True),
    ('w/o attention weighting',          'use_attention', False),
    ('w/o random projection',            'use_random_projection', False),
    ('w/o PCA',                          'use_pca', False),
    ('with Gabor features',              'use_gabor', True),
    ('with Random Fourier Features',     'use_rff', True),
    ('with binary hashing',              'use_binary_hashing', True),
    ('with graph-Laplacian',             'use_graph_laplacian', True),
    ('w/o PIL (linear SVM on features)', 'PIL', 'linear'),
    ('w/o PIL (RBF SVM on features)',    'PIL', 'rbf'),
]

DR_ROWS = PAP_ROWS  # identical structure


def build_model(cfg):
    keys = ['patch_size', 'stride', 'projection_dim', 'n_hidden',
            'activation', 'use_multi_scale', 'patch_sizes', 'strides',
            'projection_dims', 'use_advanced_features', 'use_attention',
            'use_random_projection', 'use_pca', 'use_gabor', 'use_rff',
            'use_binary_hashing', 'use_graph_laplacian', 'use_color_hist',
            'use_gradients', 'use_feature_standardization',
            'regularization', 'graph_lambda',
            'rff_dim', 'rff_gamma', 'hashing_dim', 'random_state',
            'batch_size']
    return PRP_PIL(**{k: cfg[k] for k in keys if k in cfg})


def main(dataset, eval_split='val', seeds=(42,)):
    print(f"\n=== Component-wise ablation — {dataset} — "
          f"eval_split={eval_split} ===\n")
    X_tr, X_va, X_te, y_tr, y_va, y_te, le = load_and_split(dataset)
    if eval_split == 'val':
        X_ev, y_ev = X_va, y_va
    elif eval_split == 'test':
        X_ev, y_ev = X_te, y_te
    else:
        raise ValueError(eval_split)
    print(f"Train {len(X_tr)} | Val {len(X_va)} | Test {len(X_te)}  "
          f"(evaluating on: {eval_split}, N={len(y_ev)})\n")

    base_cfg = production_config(dataset)
    rows_def = PAP_ROWS if dataset == 'papilledema' else DR_ROWS

    results, base_acc_mean = [], None
    for label, comp, val in rows_def:
        cfg = dict(base_cfg)
        print(f"  {label} ...", end='', flush=True)

        accs, times = [], []
        try:
            for seed in seeds:
                cfg_seed = dict(cfg)
                cfg_seed['random_state'] = seed

                if comp == 'PIL':
                    ext = build_model(cfg_seed)
                    ext.fit(X_tr, y_tr)
                    H_tr = ext._transform(X_tr).astype(np.float64)
                    H_ev = ext._transform(X_ev).astype(np.float64)
                    if val == 'linear':
                        clf = LinearSVC(C=1.0, max_iter=10000,
                                        random_state=seed)
                    else:
                        clf = SVC(kernel='rbf', C=1.0, gamma='scale',
                                  random_state=seed)
                    clf.fit(H_tr, y_tr)
                    acc = accuracy_score(y_ev, clf.predict(H_ev))
                    accs.append(acc * 100)
                else:
                    if comp is not None:
                        cfg_seed[comp] = val
                    model = build_model(cfg_seed)
                    t0 = time.time()
                    model.fit(X_tr, y_tr)
                    times.append(time.time() - t0)
                    acc = accuracy_score(y_ev, model.predict(X_ev))
                    accs.append(acc * 100)

            accs = np.array(accs)
            mean_acc = float(accs.mean())
            std_acc = float(accs.std(ddof=1)) if len(accs) > 1 else 0.0

            if base_acc_mean is None:
                base_acc_mean = mean_acc
            delta = mean_acc - base_acc_mean

            results.append({
                'Configuration':    label,
                'Accuracy mean (%)': round(mean_acc, 2),
                'Accuracy std (pp)': round(std_acc, 2),
                'Delta (pp)':        round(delta, 2),
                'Time mean (s)':     round(float(np.mean(times)), 1) if times else '—',
            })
            print(f"  acc={mean_acc:.2f}% (±{std_acc:.2f})   Δ={delta:+.2f} pp")
        except Exception as e:
            print(f"  ✗ failed: {e}")
            results.append({
                'Configuration':     label,
                'Accuracy mean (%)': None,
                'Accuracy std (pp)': None,
                'Delta (pp)':        None,
                'Time mean (s)':     None,
            })

    df = pd.DataFrame(results)
    suffix = '' if eval_split == 'val' else f'_{eval_split}'
    out = (f'Table_Ablation_Pap{suffix}.csv' if dataset == 'papilledema'
           else f'Table_S6_DR_Ablation{suffix}.csv')
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    print(df.to_string(index=False))

    if eval_split == 'val' and base_acc_mean is not None:
        print(f"\n Validation baseline (Full P-RP-PIL): {base_acc_mean:.2f}% "
              f"on N={len(y_ev)}")
        print(" → Keep/drop each component based on Δ on the VALIDATION split, "
              "then freeze and evaluate once on test.")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='papilledema',
                    choices=['papilledema', 'dr'])
    ap.add_argument('--eval-split', default='val', choices=['val', 'test'])
    ap.add_argument('--seeds', default='42',
                    help='Comma-separated seeds, e.g. 42 or 42,7,13')
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(',') if s.strip())
    np.random.seed(42)
    main(args.dataset, args.eval_split, seeds)
