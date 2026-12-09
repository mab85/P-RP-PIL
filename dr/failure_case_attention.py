import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import argparse
import numpy as np
import matplotlib.pyplot as plt
import data_loader
from prp_pil import PRP_PIL

def real_attention_map(model, image):
    ps = model.patch_sizes[0]
    st = model.strides[0]
    R  = model.R_list[0]
    H, W = image.shape[:2]
    weights = np.zeros((H, W), dtype=np.float32)
    counts  = np.zeros((H, W), dtype=np.float32)
    for i in range(0, H - ps + 1, st):
        for j in range(0, W - ps + 1, st):
            patch = image[i:i + ps, j:j + ps, :].flatten()
            z = np.tanh(patch @ R)
            v = float(z.var())
            weights[i:i + ps, j:j + ps] += v
            counts[i:i + ps, j:j + ps] += 1
    weights = weights / (counts + 1e-8)
    w = weights - weights.min()
    w = w / (w.max() + 1e-8)
    return w

def main(dataset):
    print(f"Loading {dataset} data...")
    if dataset == 'papilledema':
        X, y = data_loader.load_papilledema_dataset(img_size=(128, 128), max_samples_per_class=None)
        X_tr, X_va, X_te, y_tr, y_va, y_te, le = data_loader.preprocess_medical_data(
            X, y, test_size=0.15, val_size=0.15, random_state=42)
        prp = PRP_PIL(patch_size=8, stride=2, projection_dim=256, n_hidden=2048, 
                      activation='tanh', use_advanced_features=True, use_attention=True, 
                      use_gradients=True, regularization=1e-3, random_state=42)
        out_name = 'Figure_S11_Failure_Case_Attention_Pap.png'
    else:
        X_tr, X_va, X_te, y_tr, y_va, y_te, le = data_loader.load_diabetic_retinopathy_binary(
            img_size=(128, 128), max_samples_per_class=None, use_retino=False)
        prp = PRP_PIL(patch_size=6, stride=3, projection_dim=256, n_hidden=2048, 
                      activation='tanh', use_advanced_features=True, use_attention=True, 
                      use_gradients=True, regularization=1e-5, random_state=42)
        out_name = 'Figure_S12_Failure_Case_Attention_DR.png'

    print(f"Training P-RP-PIL on {dataset}...")
    prp.fit(X_tr, y_tr)
    preds = prp.predict(X_te)

    failures = np.where(preds != y_te)[0]
    if len(failures) == 0:
        print("No failures found!")
        return
    
    idx = failures[0] 
    img = X_te[idx]
    true_class = le.classes_[y_te[idx]]
    pred_class = le.classes_[preds[idx]]
    
    print(f"Generating heatmap for failure case: True={true_class}, Pred={pred_class}")
    w = real_attention_map(prp, img)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(img, alpha=0.55)
    im = ax.imshow(w, cmap='jet', alpha=0.45)
    ax.set_title(f'Failure Case ({dataset.upper()}): True={true_class}, Pred={pred_class}\n'
                 f'patch {prp.patch_sizes[0]}×{prp.patch_sizes[0]}, stride {prp.strides[0]}',
                 fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, label='Attention weight')
    fig.tight_layout()
    fig.savefig(out_name, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved: {out_name}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='papilledema', choices=['papilledema', 'dr'])
    args = parser.parse_args()
    main(args.dataset)