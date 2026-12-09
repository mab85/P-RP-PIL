import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import argparse
import numpy as np
import pandas as pd
import time
import data_loader
from prp_pil import PRP_PIL
from sklearn.metrics import accuracy_score

PATCH_SIZE = 16
STRIDE     = 4
L_VALUES   = [128, 256, 384, 512, 768]
D_RAW      = PATCH_SIZE * PATCH_SIZE * 3

def load_dataset(dataset):
    if dataset == 'papilledema':
        X, y = data_loader.load_papilledema_dataset(img_size=(128, 128), max_samples_per_class=None)
        return data_loader.preprocess_medical_data(X, y, test_size=0.15, val_size=0.15, random_state=42)
    return data_loader.load_diabetic_retinopathy_binary(img_size=(128, 128), max_samples_per_class=None, use_retino=False)

def build_model(projection_dim, use_random_projection, regularization):
    return PRP_PIL(
        patch_size=PATCH_SIZE, stride=STRIDE, projection_dim=projection_dim,
        n_hidden=2048, activation='tanh', use_advanced_features=True,
        use_attention=True, use_random_projection=use_random_projection,
        use_color_hist=False, use_gradients=True, regularization=regularization,
        random_state=42, batch_size=200)

def run_one(label, model, X_tr, y_tr, X_ev, y_ev):
    t0 = time.time()
    model.fit(X_tr, y_tr)
    t = time.time() - t0
    acc = accuracy_score(y_ev, model.predict(X_ev))
    print(f"  {label:40s}  acc = {acc * 100:.2f}%  ({t:.1f} s)")
    return dict(Configuration=label, Projection_dim=('none' if not model.use_random_projection else model.projection_dim), Accuracy_pct=round(acc * 100, 2), Time_s=round(t, 1))

def main(dataset, eval_split):
    print(f"=== L-sweep — {dataset} (eval on {eval_split}) ===")
    X_tr, X_va, X_te, y_tr, y_va, y_te, le = load_dataset(dataset)
    X_ev, y_ev = (X_va, y_va) if eval_split == 'val' else (X_te, y_te)
    
    lam = 1e-3 if dataset == 'papilledema' else 1e-5
    rows = []

    rows.append(run_one(f"No projection (raw {D_RAW}-dim patches)", build_model(D_RAW, False, lam), X_tr, y_tr, X_ev, y_ev))
    for L in L_VALUES:
        rows.append(run_one(f"Projection L = {L}", build_model(L, True, lam), X_tr, y_tr, X_ev, y_ev))

    df = pd.DataFrame(rows)
    suffix = '' if eval_split == 'val' else '_test'
    out_csv = f'Table_S1_L_sweep_{dataset}{suffix}.csv'
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='dr', choices=['papilledema', 'dr'])
    ap.add_argument('--eval-split', default='val', choices=['val', 'test'])
    args = ap.parse_args()
    np.random.seed(42)
    main(args.dataset, args.eval_split)
