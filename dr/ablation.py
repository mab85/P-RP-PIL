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
            use_multi_scale=False, patch_size=8, stride=2, projection_dim=256,
            use_attention=True, use_random_projection=True, use_pca=True,
            use_gabor=False, use_rff=False, use_binary_hashing=False, use_graph_laplacian=False,
            use_advanced_features=True, use_gradients=True, use_color_hist=False,
            n_hidden=2048, activation='tanh', regularization=1e-3, random_state=42, batch_size=200,
            patch_sizes=[4, 8, 12], strides=[2, 4, 6], projection_dims=[128, 256, 384]
        )
    else:
        return dict(
            use_multi_scale=False, patch_size=6, stride=3, projection_dim=256,
            use_attention=True, use_random_projection=True, use_pca=True,
            use_gabor=False, use_rff=False, use_binary_hashing=False, use_graph_laplacian=False,
            use_advanced_features=True, use_gradients=True, use_color_hist=False,
            n_hidden=2048, activation='tanh', regularization=1e-5, random_state=42, batch_size=200,
            patch_sizes=[4, 6, 8], strides=[1, 2, 3], projection_dims=[128, 256, 384]
        )

def load_and_split(dataset):
    if dataset == 'papilledema':
        X, y = data_loader.load_papilledema_dataset(img_size=(128, 128), max_samples_per_class=None)
        return data_loader.preprocess_medical_data(X, y, test_size=0.15, val_size=0.15, random_state=42)
    return data_loader.load_diabetic_retinopathy_binary(img_size=(128, 128), max_samples_per_class=None, use_retino=False)

PAP_ROWS = [('Full P-RP-PIL', None, None), ('w/o attention weighting', 'use_attention', False), ('w/o random projection', 'use_random_projection', False), ('w/o PCA', 'use_pca', False), ('with multi-scale patches', 'use_multi_scale', True), ('with Gabor features', 'use_gabor', True), ('with Random Fourier Features', 'use_rff', True), ('with binary hashing', 'use_binary_hashing', True), ('with graph-Laplacian', 'use_graph_laplacian', True), ('w/o PIL (linear SVM)', 'PIL', 'linear'), ('w/o PIL (RBF SVM)', 'PIL', 'rbf')]
DR_ROWS = PAP_ROWS

def build_model(cfg):
    keys = ['patch_size', 'stride', 'projection_dim', 'n_hidden', 'activation', 'use_multi_scale', 'patch_sizes', 'strides', 'projection_dims', 'use_advanced_features', 'use_attention', 'use_random_projection', 'use_pca', 'use_gabor', 'use_rff', 'use_binary_hashing', 'use_graph_laplacian', 'use_color_hist', 'use_gradients', 'regularization', 'graph_lambda', 'rff_dim', 'rff_gamma', 'hashing_dim', 'random_state', 'batch_size']
    return PRP_PIL(**{k: cfg[k] for k in keys if k in cfg})

def main(dataset, eval_split):
    print(f"\n=== Component-wise ablation — {dataset} (eval on {eval_split}) ===\n")
    X_tr, X_va, X_te, y_tr, y_va, y_te, le = load_and_split(dataset)
    X_ev, y_ev = (X_va, y_va) if eval_split == 'val' else (X_te, y_te)
    
    base_cfg = production_config(dataset)
    rows_def = PAP_ROWS if dataset == 'papilledema' else DR_ROWS
    results, base_acc = [], None

    for label, comp, val in rows_def:
        cfg = dict(base_cfg)
        print(f"  {label} ...", end='', flush=True)
        if comp == 'PIL':
            ext = build_model(cfg)
            ext.fit(X_tr, y_tr)
            H_tr = ext._transform(X_tr).astype(np.float64)
            H_ev = ext._transform(X_ev).astype(np.float64)
            clf = LinearSVC(C=1.0, max_iter=10000, random_state=42) if val == 'linear' else SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
            clf.fit(H_tr, y_tr)
            acc = accuracy_score(y_ev, clf.predict(H_ev))
            t_str = '—'
        else:
            if comp is not None: cfg[comp] = val
            model = build_model(cfg)
            t0 = time.time()
            model.fit(X_tr, y_tr)
            t_str = round(time.time() - t0, 1)
            acc = accuracy_score(y_ev, model.predict(X_ev))

        if base_acc is None: base_acc = acc
        delta = (acc - base_acc) * 100
        results.append({'Configuration': label, 'Accuracy (%)': round(acc * 100, 2), 'Delta (pp)': round(delta, 2), 'Time (s)': t_str})
        print(f"  acc={acc*100:.2f}%   Δ={delta:+.2f} pp")

    df = pd.DataFrame(results)
    suffix = '' if eval_split == 'val' else '_test'
    out = f'Table_Ablation_Pap{suffix}.csv' if dataset == 'papilledema' else f'Table_S6_DR_Ablation{suffix}.csv'
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='dr', choices=['papilledema', 'dr'])
    ap.add_argument('--eval-split', default='val', choices=['val', 'test'])
    args = ap.parse_args()
    np.random.seed(42)
    main(args.dataset, args.eval_split)
