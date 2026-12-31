"""
Paper 3 Reproduction: Screening Autism Spectrum Disorder in Children Using YOLOv26s-cls
Paper: Gautam et al., arXiv:2306.14300v2 (2026) — https://arxiv.org/abs/2306.14300

Matches the paper's exact setup:
- Dataset: Kaggle Autism Facial Image Dataset (train: 2,654 | valid->val: 80 | test: 280)
- Model: YOLOv26s classification (yolo26s-cls.pt) via Ultralytics
- Hyperparameters: 192x192, 100 epochs, batch=32, AdamW, lr0=0.0008, weight_decay=0.0008,
  cos_lr=True, warmup_epochs=3, RandAugment, erasing=0.4, fliplr=0.5, translate=0.1,
  scale=0.5, hsv=(0.015, 0.7, 0.4), mosaic=0, mixup=0, cutmix=0, dropout=0.0
- Outputs saved in outputs/:
  1. metrics_summary.json      (Accuracy, Precision, Recall, F1 vs. paper claims)
  2. confusion_matrix_test.png (Test set n=280 confusion matrix)
  3. tsne_test_embeddings.png  (2D t-SNE, perplexity=30, like Fig. 3 in paper)
  4. sample_predictions.png    (Visual grid of true vs predicted test images)

Usage:
  Full paper run (GPU recommended / Google Colab):
    python train_yolov26s_asd.py --epochs 100 --batch 32

  Quick local CPU sanity test:
    python train_yolov26s_asd.py --epochs 1 --batch 32 --max-train-per-class 32
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from ultralytics import YOLO


def prepare_ultralytics_dataset(src_data_dir: Path, dst_dir: Path, max_train_per_class: int | None = None) -> Path:
    """Copy original dataset into Ultralytics layout (mapping valid/ -> val/) without touching source."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    mapping = [("train", "train"), ("valid", "val"), ("test", "test")]
    for src_split, dst_split in mapping:
        for cls in ["Autistic", "Non_Autistic"]:
            s_dir = src_data_dir / src_split / cls
            d_dir = dst_dir / dst_split / cls
            d_dir.mkdir(parents=True, exist_ok=True)
            files = sorted(f for f in s_dir.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if src_split == "train" and max_train_per_class is not None:
                files = files[:max_train_per_class]
            for f in files:
                shutil.copy2(f, d_dir / f.name)

    counts = {
        split: {
            cls: len(list((dst_dir / split / cls).iterdir()))
            for cls in ["Autistic", "Non_Autistic"]
        }
        for split in ["train", "val", "test"]
    }
    print("Prepared Ultralytics dataset:", json.dumps(counts, indent=2))
    return dst_dir


def extract_features(model_path: Path, test_dir: Path, imgsz: int = 192):
    """Extract penultimate feature embeddings from the trained YOLOv26s-cls backbone for t-SNE."""
    yolo = YOLO(str(model_path))
    net = yolo.model
    net.eval()

    embeddings, labels, paths = [], [], []
    captured = {}

    # Hook the input to the final linear classifier layer (penultimate pooled embedding)
    last_linear = None
    for m in net.modules():
        if isinstance(m, torch.nn.Linear):
            last_linear = m

    if last_linear is None:
        return None, None, None

    def hook_fn(_module, inp, _out):
        captured["feat"] = inp[0].detach().cpu().numpy()

    handle = last_linear.register_forward_hook(hook_fn)
    device = next(net.parameters()).device

    try:
        for label_name in ["Autistic", "Non_Autistic"]:
            for fp in sorted((test_dir / label_name).iterdir()):
                if fp.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                img = Image.open(fp).convert("RGB").resize((imgsz, imgsz))
                arr = np.asarray(img, dtype=np.float32) / 255.0
                tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
                with torch.no_grad():
                    _ = net(tensor)
                embeddings.append(captured["feat"].squeeze(0))
                labels.append(label_name)
                paths.append(fp)
    finally:
        handle.remove()

    return np.vstack(embeddings), labels, paths


def save_confusion_matrix(y_true, y_pred, out_path: Path):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])  # 0=Autistic, 1=Non_Autistic
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Autistic", "Non_Autistic"])
    ax.set_yticklabels(["Autistic", "Non_Autistic"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"YOLOv26s-cls Confusion Matrix (n={len(y_true)})", fontsize=11.5, pad=10)

    for i in range(2):
        row_sum = cm[i].sum() or 1
        for j in range(2):
            pct = cm[i, j] / row_sum
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({pct:.2f})", ha="center", va="center", color=color, fontsize=12)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_tsne(embeddings, labels, out_path: Path):
    perp = min(30, max(5, len(labels) // 4))
    proj = TSNE(n_components=2, perplexity=perp, random_state=42).fit_transform(embeddings)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    for cls, color in [("Autistic", "#2563eb"), ("Non_Autistic", "#ef4444")]:
        mask = np.array([l == cls for l in labels])
        ax.scatter(proj[mask, 0], proj[mask, 1], c=color, label=cls, alpha=0.75, s=28)
    ax.set_title(f"2D t-SNE of YOLOv26s-cls Test Embeddings (perplexity={perp})")
    ax.set_xlabel("t-SNE Dim 1")
    ax.set_ylabel("t-SNE Dim 2")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_sample_predictions(paths, y_true_names, y_pred_names, confs, out_path: Path):
    # Pick 4 Autistic + 4 Non_Autistic evenly spaced
    aut_idx = [i for i, y in enumerate(y_true_names) if y == "Autistic"][:4]
    non_idx = [i for i, y in enumerate(y_true_names) if y == "Non_Autistic"][:4]
    chosen = aut_idx + non_idx

    fig, axes = plt.subplots(2, 4, figsize=(11, 5.8))
    for ax, idx in zip(axes.flat, chosen):
        img = Image.open(paths[idx]).convert("RGB")
        ax.imshow(img)
        ok = y_true_names[idx] == y_pred_names[idx]
        color = "#15803d" if ok else "#dc2626"
        ax.set_title(f"True: {y_true_names[idx]}\nPred: {y_pred_names[idx]} ({confs[idx]*100:.1f}%)",
                     fontsize=9, color=color, fontweight="bold")
        ax.axis("off")
    fig.suptitle("YOLOv26s-cls Sample Test Predictions", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    script_dir = Path(__file__).resolve().parent
    default_src = script_dir.parent / "datasets" / "3A_Kaggle_Autism_Facial_Images" / "data"

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=default_src, help="Path containing train/ valid/ test/")
    parser.add_argument("--model", type=str, default="yolo26s-cls.pt", help="Pretrained Ultralytics cls model")
    parser.add_argument("--epochs", type=int, default=100, help="Paper uses 100")
    parser.add_argument("--batch", type=int, default=32, help="Paper uses 32")
    parser.add_argument("--imgsz", type=int, default=192, help="Paper uses 192")
    parser.add_argument("--lr0", type=float, default=0.0008, help="Paper Table I best lr = 0.0008")
    parser.add_argument("--max-train-per-class", type=int, default=None, help="Optional cap for fast CPU smoke test")
    parser.add_argument("--output-dir", type=Path, default=script_dir / "outputs", help="Where to save metrics & plots")
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device} | Model: {args.model} | Epochs: {args.epochs}")

    # 1. Prepare Ultralytics folder (valid/ -> val/)
    yolo_data = prepare_ultralytics_dataset(args.data_dir, script_dir / "yolo_dataset", args.max_train_per_class)

    # 2. Load pretrained YOLOv26s-cls and train with exact Paper 3 hyperparameters
    model = YOLO(args.model)
    model.train(
        data=str(yolo_data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        optimizer="AdamW",
        lr0=args.lr0,
        weight_decay=0.0008,
        cos_lr=True,
        warmup_epochs=3.0,
        auto_augment="randaugment",
        erasing=0.4,
        fliplr=0.5,
        translate=0.1,
        scale=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        mosaic=0.0,
        mixup=0.0,
        cutmix=0.0,
        dropout=0.0,
        project=str(script_dir / "runs"),
        name="yolov26s_asd",
        exist_ok=True,
        seed=42,
    )

    best_pt = script_dir / "runs" / "yolov26s_asd" / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = script_dir / "runs" / "yolov26s_asd" / "weights" / "last.pt"
    print(f"Evaluating best weights: {best_pt}")

    # 3. Evaluate on held-out test set (280 images: 140 Autistic + 140 Non_Autistic)
    eval_model = YOLO(str(best_pt))
    test_dir = yolo_data / "test"
    class_names = eval_model.names  # dict id -> name

    y_true, y_pred, y_true_names, y_pred_names, confs, img_paths = [], [], [], [], [], []
    for cls_name, cls_label in [("Autistic", 0), ("Non_Autistic", 1)]:
        for fp in sorted((test_dir / cls_name).iterdir()):
            if fp.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            res = eval_model.predict(str(fp), imgsz=args.imgsz, device=device, verbose=False)[0]
            pred_id = int(res.probs.top1)
            pred_name = class_names[pred_id]
            conf = float(res.probs.top1conf)
            pred_label = 0 if pred_name == "Autistic" else 1

            y_true.append(cls_label)
            y_pred.append(pred_label)
            y_true_names.append(cls_name)
            y_pred_names.append(pred_name)
            confs.append(conf)
            img_paths.append(fp)

    # Positive class = Autistic (pos_label=0) to match Paper 3's Table I / II / Fig. 4
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)

    summary = {
        "model": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch,
        "imgsz": args.imgsz,
        "optimizer": "AdamW",
        "lr0": args.lr0,
        "device": str(device),
        "test_images": len(y_true),
        "train_cap_per_class": args.max_train_per_class,
        "metrics": {
            "accuracy_pct": round(acc * 100, 2),
            "precision_pct": round(prec * 100, 2),
            "recall_pct": round(rec * 100, 2),
            "f1_score_pct": round(f1 * 100, 2),
        },
        "paper3_reference_100ep": {
            "accuracy_pct": 92.86,
            "precision_pct": 92.25,
            "recall_pct": 93.57,
            "f1_score_pct": 92.91,
        },
        "best_weights": str(best_pt),
    }

    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_confusion_matrix(y_true, y_pred, out_dir / "confusion_matrix_test.png")
    save_sample_predictions(img_paths, y_true_names, y_pred_names, confs, out_dir / "sample_predictions.png")

    embs, emb_labels, _ = extract_features(best_pt, test_dir, imgsz=args.imgsz)
    if embs is not None:
        save_tsne(embs, emb_labels, out_dir / "tsne_test_embeddings.png")

    print("\n================ RESULTS ================")
    print(json.dumps(summary["metrics"], indent=2))
    print("Paper 3 (100 epochs reference):", json.dumps(summary["paper3_reference_100ep"]))
    print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
