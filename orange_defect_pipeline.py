import os, sys, warnings
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter

from skimage.feature import local_binary_pattern
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             precision_score, classification_report,
                             confusion_matrix)
from sklearn.pipeline import Pipeline
import joblib

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

warnings.filterwarnings("ignore")

# ── CONFIG ────────────────────────────────────────────────────────────────────
IMG_SIZE    = 224
BATCH_SIZE  = 32
EPOCHS      = 25
RANDOM_SEED = 42
LBP_RADIUS  = 3
LBP_POINTS  = 8 * LBP_RADIUS

CLASS_NAMES   = ["fresh", "blackspot", "canker", "grenning"]
SPOIL_CLASSES = ["blackspot", "canker", "grenning"]

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

print(f"\n{'='*60}")
print("  ORANGE DEFECT DETECTION PIPELINE  — GreenPod Labs")
print(f"{'='*60}")


# ── 1. LOAD + EDA ─────────────────────────────────────────────────────────────

def load_split(split_dir: Path):
    paths, labels = [], []
    for cls in CLASS_NAMES:
        folder = split_dir / cls
        if not folder.exists():
            print(f"  [WARN] folder not found: {folder}")
            continue
        imgs = (list(folder.glob("*.jpg")) +
                list(folder.glob("*.jpeg")) +
                list(folder.glob("*.png")))
        paths.extend(imgs)
        labels.extend([cls] * len(imgs))
        print(f"  {cls:12s}: {len(imgs):4d} images")
    return paths, labels


def eda(tr_paths, tr_labels, te_paths, te_labels):
    tr_cnt = Counter(tr_labels)
    te_cnt = Counter(te_labels)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x, w = np.arange(len(CLASS_NAMES)), 0.35
    b1 = axes[0].bar(x-w/2, [tr_cnt[c] for c in CLASS_NAMES], w,
                     label='Train', color='darkorange', edgecolor='black')
    b2 = axes[0].bar(x+w/2, [te_cnt[c] for c in CLASS_NAMES], w,
                     label='Test',  color='steelblue',  edgecolor='black')
    axes[0].bar_label(b1, padding=2); axes[0].bar_label(b2, padding=2)
    axes[0].set_xticks(x); axes[0].set_xticklabels(CLASS_NAMES)
    axes[0].set_title("Class Distribution (Train vs Test)")
    axes[0].legend()
    max_c = max(tr_cnt.values()); min_c = min(tr_cnt.values())
    ratio = max_c / min_c
    stats = (f"Train images   : {len(tr_labels)}\n"
             f"Test  images   : {len(te_labels)}\n"
             f"Classes        : {len(CLASS_NAMES)}\n"
             f"Imbalance ratio: {ratio:.2f}x\n\n"
             + ("WARN: Imbalance > 3x!" if ratio > 3 else "OK: Balanced dataset"))
    axes[1].text(0.05, 0.5, stats, fontsize=12, va='center',
                 family='monospace', transform=axes[1].transAxes)
    axes[1].axis('off'); axes[1].set_title("Dataset Statistics")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR/"eda_class_distribution.png", dpi=150)
    plt.close()
    print(f"\n  [EDA] Imbalance ratio: {ratio:.2f}x")
    return ratio


# ── 2. CLASSICAL PIPELINE ─────────────────────────────────────────────────────

def extract_features(img_path):
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    img = cv2.resize(img, (128, 128))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    feats = []
    for ch, maxv in zip([0,1,2],[180,256,256]):
        h = cv2.calcHist([hsv],[ch],None,[32],[0,maxv]).flatten()
        feats.append(h / (h.sum()+1e-7))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lbp  = local_binary_pattern(gray, LBP_POINTS, LBP_RADIUS, method='uniform')
    n_bins = LBP_POINTS + 2
    lh, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    feats.append(lh.astype(float) / (lh.sum()+1e-7))
    return np.concatenate(feats)


def run_classical(tr_paths, tr_labels, te_paths, te_labels):
    print("\n" + "="*60)
    print("  APPROACH 1 — Classical: HSV + LBP + SVM")
    print("="*60)
    print("  Extracting features ...")
    X_tr, y_tr, X_te, y_te = [], [], [], []
    for p, l in zip(tr_paths, tr_labels):
        f = extract_features(p)
        if f is not None: X_tr.append(f); y_tr.append(l)
    for p, l in zip(te_paths, te_labels):
        f = extract_features(p)
        if f is not None: X_te.append(f); y_te.append(l)

    le = LabelEncoder().fit(CLASS_NAMES)
    y_tr_enc = le.transform(y_tr)
    y_te_enc = le.transform(y_te)

    model = Pipeline([
        ('scaler', StandardScaler()),
        ('svm',    SVC(kernel='rbf', C=10, gamma='scale',
                       class_weight='balanced', probability=True,
                       random_state=RANDOM_SEED))
    ])
    print("  Training SVM ...")
    model.fit(X_tr, y_tr_enc)
    y_pred = model.predict(X_te)

    m = dict(acc=accuracy_score(y_te_enc, y_pred),
             f1=f1_score(y_te_enc, y_pred, average='weighted'),
             rec=recall_score(y_te_enc, y_pred, average='weighted'),
             pre=precision_score(y_te_enc, y_pred, average='weighted'))

    print(f"\n  Accuracy  : {m['acc']*100:.2f}%")
    print(f"  Precision : {m['pre']*100:.2f}%")
    print(f"  Recall    : {m['rec']*100:.2f}%")
    print(f"  F1-Score  : {m['f1']*100:.2f}%")
    print("\n" + classification_report(y_te_enc, y_pred, target_names=le.classes_))

    _plot_cm(y_te_enc, y_pred, list(le.classes_), "Classical_SVM")
    joblib.dump(model, OUTPUT_DIR/"classical_svm.pkl")
    joblib.dump(le,    OUTPUT_DIR/"label_encoder.pkl")
    return m, model, le


# ── 3. DEEP LEARNING PIPELINE ─────────────────────────────────────────────────

def run_deep_learning(data_root: Path):
    print("\n" + "="*60)
    print("  APPROACH 2 — Deep Learning: MobileNetV2")
    print("="*60)

    aug = ImageDataGenerator(
        rescale=1./255, rotation_range=20,
        width_shift_range=0.1, height_shift_range=0.1,
        zoom_range=0.15, horizontal_flip=True,
        brightness_range=[0.8, 1.2], validation_split=0.15)
    plain = ImageDataGenerator(rescale=1./255)

    train_ds = aug.flow_from_directory(str(data_root/"train"),
        target_size=(IMG_SIZE,IMG_SIZE), batch_size=BATCH_SIZE,
        classes=CLASS_NAMES, class_mode='categorical',
        subset='training', seed=RANDOM_SEED)
    val_ds = aug.flow_from_directory(str(data_root/"train"),
        target_size=(IMG_SIZE,IMG_SIZE), batch_size=BATCH_SIZE,
        classes=CLASS_NAMES, class_mode='categorical',
        subset='validation', seed=RANDOM_SEED)
    test_ds = plain.flow_from_directory(str(data_root/"test"),
        target_size=(IMG_SIZE,IMG_SIZE), batch_size=BATCH_SIZE,
        classes=CLASS_NAMES, class_mode='categorical', shuffle=False)

    base = MobileNetV2(input_shape=(IMG_SIZE,IMG_SIZE,3),
                       include_top=False, weights='imagenet')
    base.trainable = False
    x   = layers.GlobalAveragePooling2D()(base.output)
    x   = layers.Dense(256, activation='relu')(x)
    x   = layers.Dropout(0.4)(x)
    x   = layers.Dense(128, activation='relu')(x)
    x   = layers.Dropout(0.3)(x)
    out = layers.Dense(len(CLASS_NAMES), activation='softmax')(x)
    model = Model(base.input, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss='categorical_crossentropy', metrics=['accuracy'])

    cbs = [EarlyStopping(patience=5, restore_best_weights=True,
                          monitor='val_accuracy'),
           ReduceLROnPlateau(factor=0.5, patience=3, verbose=1)]

    print("\n  [Phase 1] Head training ...")
    h1 = model.fit(train_ds, validation_data=val_ds,
                   epochs=EPOCHS, callbacks=cbs, verbose=1)

    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss='categorical_crossentropy', metrics=['accuracy'])
    print("\n  [Phase 2] Fine-tuning ...")
    h2 = model.fit(train_ds, validation_data=val_ds,
                   epochs=10, callbacks=cbs, verbose=1)

    y_prob = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = test_ds.classes

    m = dict(acc=accuracy_score(y_true, y_pred),
             f1=f1_score(y_true, y_pred, average='weighted'),
             rec=recall_score(y_true, y_pred, average='weighted'),
             pre=precision_score(y_true, y_pred, average='weighted'))

    print(f"\n  Accuracy  : {m['acc']*100:.2f}%")
    print(f"  Precision : {m['pre']*100:.2f}%")
    print(f"  Recall    : {m['rec']*100:.2f}%")
    print(f"  F1-Score  : {m['f1']*100:.2f}%")
    print("\n" + classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    _plot_cm(y_true, y_pred, CLASS_NAMES, "MobileNetV2")
    _plot_history(h1, h2)
    model.save(str(OUTPUT_DIR/"mobilenetv2_orange.h5"))
    return m, model


# ── 4. SPOILAGE PERCENTAGE ────────────────────────────────────────────────────

def spoilage_pct(img_path: str, save=True):
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(img_path)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    fruit_mask = cv2.inRange(hsv,
        np.array([5, 80, 80], np.uint8), np.array([35,255,255], np.uint8))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11,11))
    fruit_mask = cv2.morphologyEx(fruit_mask, cv2.MORPH_CLOSE, k)
    fruit_mask = cv2.morphologyEx(fruit_mask, cv2.MORPH_OPEN,  k)
    fruit_px = max(int(fruit_mask.sum()/255), 1)

    sp1 = cv2.inRange(hsv, np.array([0, 50, 20],np.uint8),
                          np.array([25,255,200],np.uint8))
    sp2 = cv2.inRange(hsv, np.array([160,50,20],np.uint8),
                          np.array([180,255,200],np.uint8))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, dark = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
    spoil = cv2.bitwise_and(
        cv2.bitwise_or(cv2.bitwise_or(sp1, sp2), dark), fruit_mask)
    spoil_px = int(spoil.sum()/255)
    pct = min(spoil_px/fruit_px*100, 100.0)

    cls_name = Path(img_path).parent.name
    print(f"  {cls_name:12s} | fruit px: {fruit_px:6,} | "
          f"spoil px: {spoil_px:6,} | spoilage: {pct:6.2f}%")

    if save:
        overlay = rgb.copy()
        overlay[spoil > 0] = [255, 0, 0]
        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        for a, im, t in zip(ax, [rgb, fruit_mask, overlay],
            ["Original", "Fruit Mask", f"Spoilage: {pct:.1f}%"]):
            a.imshow(im, cmap='gray' if im.ndim==2 else None)
            a.set_title(t, fontsize=11); a.axis('off')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR/f"spoilage_{cls_name}.png", dpi=150)
        plt.close()
    return pct


def run_spoilage(data_root: Path):
    print("\n" + "="*60)
    print("  SPOILAGE PERCENTAGE ANALYSIS")
    print("="*60)
    results = {}
    for cls in SPOIL_CLASSES:
        folder = data_root/"train"/cls
        imgs = (list(folder.glob("*.jpg")) +
                list(folder.glob("*.jpeg")) +
                list(folder.glob("*.png")))
        if imgs:
            results[cls] = spoilage_pct(imgs[0], save=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#d62728' if v > 50 else '#ff7f0e' for v in results.values()]
    bars = ax.bar(results.keys(), results.values(),
                  color=colors, edgecolor='black')
    ax.bar_label(bars, fmt='%.1f%%', padding=3)
    ax.set_title("Spoilage % by Defect Type", fontsize=13)
    ax.set_ylabel("Spoilage %"); ax.set_ylim(0, 115)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR/"spoilage_summary.png", dpi=150); plt.close()
    return results


# ── 5. COMPARE + EXAMPLE RUN ─────────────────────────────────────────────────

def compare(cm, dm):
    keys   = ["acc","f1","rec","pre"]
    labels = ["Accuracy","F1-Score","Recall","Precision"]
    x, w   = np.arange(len(keys)), 0.35
    fig, ax = plt.subplots(figsize=(10,5))
    b1 = ax.bar(x-w/2, [cm[k]*100 for k in keys], w,
                label='Classical (HSV+LBP+SVM)', color='steelblue')
    b2 = ax.bar(x+w/2, [dm[k]*100 for k in keys], w,
                label='MobileNetV2', color='darkorange')
    ax.bar_label(b1, fmt='%.1f%%', padding=2, fontsize=9)
    ax.bar_label(b2, fmt='%.1f%%', padding=2, fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Score (%)"); ax.set_ylim(0, 115)
    ax.set_title("Classical vs Deep Learning — Performance Comparison")
    ax.legend(); plt.tight_layout()
    plt.savefig(OUTPUT_DIR/"model_comparison.png", dpi=150); plt.close()

    print("\n" + "="*60)
    print("  FINAL COMPARISON")
    print("="*60)
    print(f"  {'Metric':12s} | {'Classical':>10s} | {'MobileNetV2':>12s} | Winner")
    print(f"  {'-'*52}")
    for k, l in zip(keys, labels):
        w_str = "MobileNetV2" if dm[k] > cm[k] else "Classical"
        print(f"  {l:12s} | {cm[k]*100:8.2f}% | {dm[k]*100:10.2f}% | {w_str}")


def example_run(data_root, dl_model, le, svm_model):
    print("\n" + "="*60)
    print("  EXAMPLE RUN — Single Image Inference")
    print("="*60)
    imgs = (list((data_root/"test"/"blackspot").glob("*.jpg")) +
            list((data_root/"test"/"blackspot").glob("*.png")))
    if not imgs:
        print("  [SKIP] No blackspot test images found.")
        return
    img_path = imgs[0]
    print(f"  Image: {img_path}")

    img_arr = cv2.resize(
        cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB),
        (IMG_SIZE, IMG_SIZE)) / 255.0
    probs  = dl_model.predict(np.expand_dims(img_arr, 0), verbose=0)[0]
    dl_cls = CLASS_NAMES[np.argmax(probs)]
    dl_con = probs.max()*100
    print(f"\n  [MobileNetV2] Predicted: {dl_cls}  ({dl_con:.1f}%)")
    for i, p in enumerate(probs):
        print(f"    {CLASS_NAMES[i]:12s}  {p*100:5.1f}%  {'|'*int(p*30)}")

    feat    = extract_features(img_path)
    svm_enc = svm_model.predict([feat])[0]
    svm_con = svm_model.predict_proba([feat])[0].max()*100
    svm_cls = le.inverse_transform([svm_enc])[0]
    print(f"\n  [Classical SVM] Predicted: {svm_cls}  ({svm_con:.1f}%)")

    pct = spoilage_pct(img_path, save=True)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB))
    ax.set_title(f"DL: {dl_cls} ({dl_con:.1f}%) | SVM: {svm_cls} ({svm_con:.1f}%)\n"
                 f"Spoilage: {pct:.1f}%", fontsize=10)
    ax.axis('off'); plt.tight_layout()
    plt.savefig(OUTPUT_DIR/"example_run.png", dpi=150); plt.close()
    print(f"\n  Saved: outputs/example_run.png")


# ── UTILITIES ─────────────────────────────────────────────────────────────────

def _plot_cm(y_true, y_pred, classes, name):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR/f"confusion_{name}.png", dpi=150); plt.close()


def _plot_history(h1, h2):
    acc  = h1.history['accuracy']     + h2.history['accuracy']
    val  = h1.history['val_accuracy'] + h2.history['val_accuracy']
    loss = h1.history['loss']         + h2.history['loss']
    vloss= h1.history['val_loss']     + h2.history['val_loss']
    ep   = range(1, len(acc)+1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(ep, acc, label='Train')
    axes[0].plot(ep, val, label='Val')
    axes[0].axvline(len(h1.history['accuracy']),
                    color='grey', linestyle='--', label='Fine-tune start')
    axes[0].set_title("MobileNetV2 Accuracy"); axes[0].legend()
    axes[1].plot(ep, loss, label='Train')
    axes[1].plot(ep, vloss, label='Val')
    axes[1].axvline(len(h1.history['accuracy']),
                    color='grey', linestyle='--')
    axes[1].set_title("MobileNetV2 Loss"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR/"training_history.png", dpi=150); plt.close()


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print('Usage: python orange_defect_pipeline.py <dataset_root>')
        print('e.g.   python orange_defect_pipeline.py "C:/Downloads/Orange Dataset"')
        sys.exit(1)

    root = Path(sys.argv[1])
    assert (root/"train").exists() and (root/"test").exists(), \
        f"train/ and test/ not found inside {root}"

    print(f"\n  Dataset: {root.resolve()}")

    print("\n  [TRAIN]")
    tr_paths, tr_labels = load_split(root/"train")
    print("  [TEST]")
    te_paths, te_labels = load_split(root/"test")

    eda(tr_paths, tr_labels, te_paths, te_labels)
    spoilage_results = run_spoilage(root)
    cl_metrics, svm_model, le = run_classical(tr_paths, tr_labels,
                                               te_paths, te_labels)
    dl_metrics, dl_model = run_deep_learning(root)
    compare(cl_metrics, dl_metrics)
    example_run(root, dl_model, le, svm_model)

    print(f"\n{'='*60}")
    print(f"  DONE — outputs saved to: {OUTPUT_DIR.resolve()}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()