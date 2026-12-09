# Usage:
#   python L_sweep.py --eval-split val
#   python L_sweep.py --eval-split test
#   python L_sweep.py --eval-split val --seeds 42,7,13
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


# Fixed sweep design (unchanged from the manuscript)
PATCH_SIZE = 16                              # raw patch dim D = 16*16*3 = 768
STRIDE     = 4
L_VALUES   = [128, 256, 384, 512, 768]
D_RAW      = PATCH_SIZE * PATCH_SIZE * 3     # = 768


def load_papilledema():
    X, y = data_loader.load_papilledema_dataset(
        img_size=(128, 128), max_samples_per_class=None)
    return data_loader.preprocess_medical_data(
        X, y, test_size=0.15, val_size=0.15, random_state=42)


def build_model(projection_dim, use_random_projection=True, seed=42):
    return PRP_PIL(
        patch_size=PATCH_SIZE,
        stride=STRIDE,
        projection_dim=projection_dim,
        n_hidden=2048,
        activation='tanh',
        use_advanced_features=True,
        use_attention=True,
        use_random_projection=use_random_projection,
        use_color_hist=False,
        use_gradients=True,
        regularization=1e-3,
        random_state=seed,
        batch_size=200)


def main(eval_split='val', seeds=(42,)):
    print("=" * 74)
    print("Supplementary experiment — random projection information loss")
    print(f"eval_split={eval_split}  |  Patch size {PATCH_SIZE}×{PATCH_SIZE} "
          f"(raw patch dim D = {D_RAW})")
    print("=" * 74)

    X_tr, X_va, X_te, y_tr, y_va, y_te, le = load_papilledema()
    if eval_split == 'val':
        X_ev, y_ev = X_va, y_va
    elif eval_split == 'test':
        X_ev, y_ev = X_te, y_te
    else:
        raise ValueError(eval_split)

    print(f"Train {X_tr.shape[0]}  Val {X_va.shape[0]}  Test {X_te.shape[0]}  "
          f"(evaluating on: {eval_split}, N={len(y_ev)})\n")

    rows = []

    def _entry(label, projection_dim, use_random_projection):
        accs, times, proj_dims = [], [], []
        for seed in seeds:
            mdl = build_model(projection_dim, use_random_projection, seed=seed)
            t0 = time.time()
            mdl.fit(X_tr, y_tr)
            t = time.time() - t0
            acc = accuracy_score(y_ev, mdl.predict(X_ev))
            accs.append(acc * 100); times.append(t)
            proj_dims.append('none' if not mdl.use_random_projection
                             else mdl.projection_dim)
        accs = np.array(accs); times = np.array(times)
        std = accs.std(ddof=1) if len(accs) > 1 else 0.0
        print(f"  {label:38s}  acc = {accs.mean():.2f}% (±{std:.2f})  "
              f"time = {times.mean():.1f} s")
        return dict(
            Configuration=label,
            Projection_dim=proj_dims[0],
            Accuracy_mean_pct=round(accs.mean(), 2),
            Accuracy_std_pp=round(std, 2),
            Time_mean_s=round(times.mean(), 1))

    print("(A) Baseline — raw patches fed directly to the hidden layer")
    rows.append(_entry(f"No projection (raw {D_RAW}-dim patches)",
                       projection_dim=D_RAW,
                       use_random_projection=False))

    print("\n(B) Projection-dimension sweep")
    for L in L_VALUES:
        rows.append(_entry(f"Projection L = {L}",
                           projection_dim=L,
                           use_random_projection=True))

    df = pd.DataFrame(rows)
    suffix = '' if eval_split == 'val' else f'_{eval_split}'
    out_csv = f'Table_S1_L_sweep{suffix}.csv'
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")
    print(df.to_string(index=False))

    baseline = rows[0]['Accuracy_mean_pct']
    l256 = next((r for r in rows if r['Projection_dim'] == 256), None)
    if l256:
        drop = baseline - l256['Accuracy_mean_pct']
        print("\nSummary")
        print(f"  Raw {D_RAW}-dim baseline accuracy : {baseline:.2f}%")
        print(f"  Projection L = 256 accuracy       : {l256['Accuracy_mean_pct']:.2f}%")
        print(f"  Information loss (768 → 256)      : {drop:.2f} pp")

    sweep = rows[1:]
    if sweep:
        spread = max(r['Accuracy_mean_pct'] for r in sweep) - \
                 min(r['Accuracy_mean_pct'] for r in sweep)
        print(f"\n  Range across L values = {spread:.2f} pp")

    if eval_split == 'val' and len(df) > 1:
        cand = df.iloc[1:]
        best = cand.loc[cand['Accuracy_mean_pct'].idxmax()]
        print(f"\n Validation-selected L = {best['Projection_dim']} "
              f"({best['Accuracy_mean_pct']:.2f}% ± {best['Accuracy_std_pp']:.2f} pp)")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval-split', default='val', choices=['val', 'test'])
    ap.add_argument('--seeds', default='42',
                    help='Comma-separated seeds, e.g. 42 or 42,7,13')
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(',') if s.strip())
    np.random.seed(42)
    main(args.eval_split, seeds)
