import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import stats
from sklearn.metrics import accuracy_score
from tensorflow.keras.applications import ResNet50, DenseNet121, MobileNetV2, EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical
import data_loader
from prp_pil import PRP_PIL

DATASET = 'papilledema'  # change to 'papilledema' for Pap
SEEDS = [42, 7, 13, 21, 99]

def build_dl(name, num_classes=2):
    if name == 'ResNet-50':
        base = ResNet50(weights='imagenet', include_top=False, input_shape=(128, 128, 3)); h = 512
    elif name == 'DenseNet-121':
        base = DenseNet121(weights='imagenet', include_top=False, input_shape=(128, 128, 3)); h = 512
    elif name == 'MobileNetV2':
        base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(128, 128, 3)); h = 256
    elif name == 'EfficientNet-B0':
        base = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(128, 128, 3)); h = 256
    
    base.trainable = False
    inputs = tf.keras.Input(shape=(128, 128, 3))
    x = base(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(h, activation='relu')(x)
    x = Dropout(0.3)(x)
    out = Dense(num_classes, activation='softmax')(x)
    m = Model(inputs, out)
    m.compile(optimizer=Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
    return m

def main():
    if DATASET == 'papilledema':
        X, y = data_loader.load_papilledema_dataset(img_size=(128, 128), max_samples_per_class=None)
        X_tr, X_va, X_te, y_tr, y_va, y_te, le = data_loader.preprocess_medical_data(X, y, test_size=0.15, val_size=0.15, random_state=42)
    else:
        X_tr, X_va, X_te, y_tr, y_va, y_te, le = data_loader.load_diabetic_retinopathy_binary(img_size=(128, 128), max_samples_per_class=None, use_retino=False)
    
    num_classes = len(le.classes_)
    y_tr_c = to_categorical(y_tr, num_classes=num_classes)
    y_va_c = to_categorical(y_va, num_classes=num_classes)

    models = ['P-RP-PIL', 'ResNet-50', 'DenseNet-121', 'MobileNetV2', 'EfficientNet-B0']
    results = {m: [] for m in models}
    predictions = {m: [] for m in models}

    print(f"Running {len(SEEDS)} seeds for {DATASET}...")
    for seed in SEEDS:
        print(f"\n--- Seed {seed} ---")
        np.random.seed(seed); tf.random.set_seed(seed); tf.keras.utils.set_random_seed(seed)

        # P-RP-PIL
        prp = PRP_PIL(patch_size=6 if DATASET=='dr' else 8, stride=3 if DATASET=='dr' else 2, 
                      projection_dim=256, n_hidden=2048, activation='tanh', 
                      use_advanced_features=True, use_attention=True, use_gradients=True, 
                      regularization=1e-5 if DATASET=='dr' else 1e-3, random_state=seed)
        prp.fit(X_tr, y_tr)
        pred_prp = prp.predict(X_te)
        results['P-RP-PIL'].append(accuracy_score(y_te, pred_prp) * 100)
        predictions['P-RP-PIL'].append(pred_prp)
        print(f"P-RP-PIL: {results['P-RP-PIL'][-1]:.2f}%")

        # Baselines
        for name in models[1:]:
            model = build_dl(name, num_classes)
            scale = 255.0 if name == 'EfficientNet-B0' else 1.0
            cb = [EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]
            model.fit(X_tr * scale, y_tr_c, validation_data=(X_va * scale, y_va_c), 
                      epochs=30, batch_size=32, callbacks=cb, verbose=0)
            pred = np.argmax(model.predict(X_te * scale, verbose=0), axis=1)
            results[name].append(accuracy_score(y_te, pred) * 100)
            predictions[name].append(pred)
            print(f"{name}: {results[name][-1]:.2f}%")
            tf.keras.backend.clear_session()

    # Paired t-test
    print("\n--- Results (Mean ± SD) and Paired t-test vs P-RP-PIL ---")
    prp_preds = np.array(predictions['P-RP-PIL'])
    df_rows = []
    for name in models:
        mean = np.mean(results[name])
        std = np.std(results[name], ddof=1)
        if name == 'P-RP-PIL':
            p_val = '-'
        else:
            # Paired t-test on the raw prediction arrays (flattened)
            t_stat, p_val = stats.ttest_rel(prp_preds.flatten(), np.array(predictions[name]).flatten())
            p_val = f"{p_val:.4f}"
        df_rows.append({'Model': name, 'Accuracy Mean (%)': f"{mean:.2f}", 'SD (pp)': f"{std:.2f}", 'p-value vs P-RP-PIL': p_val})
    
    df = pd.DataFrame(df_rows)
    print(df.to_string(index=False))
    df.to_csv(f'Table_S8_{DATASET}_multi_seed_baselines.csv', index=False)
    print(f"\nSaved: Table_S8_{DATASET}_multi_seed_baselines.csv")

if __name__ == '__main__':
    main()