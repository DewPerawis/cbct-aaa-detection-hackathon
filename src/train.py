"""Train the CBCT classifier on a local dataset, then predict the test folder if there is one.

Expected layout:
    <data-dir>/train/img/             grayscale slices
    <data-dir>/train/dataset_info.csv img_name column plus one 0/1 column per class
    <data-dir>/train/class_labels.json {"class name": output index}
    <data-dir>/test/img/              optional, unlabeled slices
    <data-dir>/test/dataset_info.csv  optional, img_name column
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from metrics import DEFAULT_THRESHOLD, apply_threshold, compute_macro_f1, sigmoid
from splits import split_train_val_indices


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a one-channel MobileNetV2 on CBCT slices.")
    parser.add_argument("--data-dir", required=True, help="local dataset folder (never committed)")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--pos-weight", type=float, default=1.5)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="sigmoid decision threshold, not a score")
    parser.add_argument("--split-seed", type=int, default=None,
                        help="random split with this seed; by default the file order is kept")
    parser.add_argument("--first-conv", choices=["mean", "random"], default="mean",
                        help="start of the one-channel input layer; the recorded run used random")
    parser.add_argument("--no-pretrained", action="store_true", help="do not download ImageNet weights")
    parser.add_argument("--output-dir", default="runs/latest")
    return parser.parse_args(argv)


def check_data_dir(data_dir):
    train_dir = Path(data_dir) / "train"
    needed = [train_dir / "img", train_dir / "dataset_info.csv", train_dir / "class_labels.json"]
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing: " + ", ".join(missing) + ". The CBCT data is restricted, so it is "
            "intentionally not in this repository. Point --data-dir at a dataset you are "
            "authorized to use, in the layout described at the top of src/train.py.")
    return train_dir


def run_epoch(model, loader, loss_fn, device, threshold, optimizer=None):
    """Run one pass and return (mean batch loss, macro F1). Trains when an optimizer is given."""
    import numpy as np
    import torch

    model.train(optimizer is not None)
    total, truths, logits = 0.0, [], []
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            output = model(x)
            loss = loss_fn(output, y)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item()
            truths.append(y.cpu().numpy())
            logits.append(output.detach().cpu().numpy())
    predictions = apply_threshold(sigmoid(np.concatenate(logits)), threshold)
    return total / len(loader), compute_macro_f1(np.concatenate(truths), predictions)


def predict(model, loader, device, threshold):
    import numpy as np
    import torch

    model.eval()
    with torch.no_grad():
        logits = [model(x.to(device)).cpu().numpy() for x in loader]
    return apply_threshold(sigmoid(np.concatenate(logits)), threshold)


def main(argv=None):
    args = parse_args(argv)
    train_dir = check_data_dir(args.data_dir)

    import torch
    from torch.utils.data import DataLoader, Subset

    from dataset import CBCTDataset
    from model import (build_cbct_mobilenet_v2, build_training_components, load_checkpoint,
                       save_checkpoint)

    class_labels = json.loads((train_dir / "class_labels.json").read_text(encoding="utf-8"))
    data = CBCTDataset(train_dir / "img", pd.read_csv(train_dir / "dataset_info.csv"), class_labels)
    train_rows, val_rows = split_train_val_indices(len(data), seed=args.split_seed)
    train_loader = DataLoader(Subset(data, train_rows), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(Subset(data, val_rows), batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_cbct_mobilenet_v2(len(class_labels), pretrained=not args.no_pretrained,
                                    first_conv=args.first_conv).to(device)
    loss_fn, optimizer, scheduler, early_stopping = build_training_components(
        model, lr=args.lr, pos_weight=args.pos_weight)
    loss_fn.to(device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "best_model.pth"
    best_loss, history = float("inf"), []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_f1 = run_epoch(model, train_loader, loss_fn, device, args.threshold, optimizer)
        val_loss, val_f1 = run_epoch(model, val_loader, loss_fn, device, args.threshold)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_macro_f1": train_f1,
                        "val_loss": val_loss, "val_macro_f1": val_f1})
        pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False, float_format="%.4f")
        print(f"Epoch {epoch}: train loss {train_loss:.4f}, train F1 {train_f1:.4f}, "
              f"val loss {val_loss:.4f}, val F1 {val_f1:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(model, checkpoint)
        scheduler.step(val_loss)
        if early_stopping(val_loss):
            print("Early stopping.")
            break

    test_dir = Path(args.data_dir) / "test"
    if (test_dir / "dataset_info.csv").exists():
        load_checkpoint(model, checkpoint, device)
        info = pd.read_csv(test_dir / "dataset_info.csv")
        test_data = CBCTDataset(test_dir / "img", info, class_labels, has_labels=False)
        labels = predict(model, DataLoader(test_data, batch_size=args.batch_size), device, args.threshold)
        result = info[["img_name"]].copy()
        for name, index in class_labels.items():
            result[name] = labels[:, index]
        result.to_csv(output_dir / "prediction.csv", index=False)
        print(f"Predictions saved to {output_dir / 'prediction.csv'}")


if __name__ == "__main__":
    main()
