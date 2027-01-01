import argparse
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.score_clip import load_classifier
from src.train_classifier import CROP, predict, train_epoch

SPLIT_FILE = Path("splits/emopia.csv")
GRIDS = Path("data/processed/emopia")
PATIENCE = 10
# EMOPIA only says which quarter of the mood map a clip is in, so aim for the middle of it.
# mood: (valence, arousal)
MOOD_TARGETS = {1: (0.5, 0.5), 2: (-0.5, 0.5), 3: (-0.5, -0.5), 4: (0.5, -0.5)}

def load_split(df, split):
    rows = df[df["split"] == split]
    grids = []
    for clip_id in rows["clip_id"]:
        grid = np.load(GRIDS / f"{clip_id}.npy")
        if grid.shape[1] < CROP:                 # shorter than 10 s: repeat it
            grid = np.pad(grid, ((0, 0), (0, CROP - grid.shape[1])), mode="wrap")
        grids.append(grid)
    labels = np.array([MOOD_TARGETS[mood] for mood in rows["mood"]], dtype=np.float32)
    return grids, labels

def accuracy(labels, predicted):
    """Share of clips placed on the correct side of 0."""
    correct = (labels > 0) == (predicted > 0)
    return {"valence": correct[:, 0].mean(), "arousal": correct[:, 1].mean(),
            "all 4 moods": correct.all(axis=1).mean()}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("weights/classifier_piano.pt"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--smoke", action="store_true", help="tiny run to catch bugs")
    parser.add_argument("--test", action="store_true", help="final score on the test songs")
    args = parser.parse_args()

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(SPLIT_FILE)
    train_x, train_y = load_split(df, "train")
    val_x, val_y = load_split(df, "val")
    if args.smoke:
        train_x, train_y, args.epochs = train_x[:32], train_y[:32], 2

    model = load_classifier().to(device)         # start from what it learned on DEAM
    before = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    best_loss, best_weights, waited = np.inf, None, 0
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, optimizer, train_x, train_y, rng, device)
        predicted = predict(model, val_x, device)
        val_loss = np.mean((predicted - val_y) ** 2)
        acc = accuracy(val_y, predicted)
        print(f"epoch {epoch:2d}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"valence {acc['valence']:.2f}  arousal {acc['arousal']:.2f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_weights, waited = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited == PATIENCE:
                break

    model.load_state_dict(best_weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_weights, args.out)

    for split in ["val", "test"] if args.test else ["val"]:
        x, y = load_split(df, split)
        results = pd.DataFrame([
            {"model": "DEAM only", **accuracy(y, predict(before, x, device))},
            {"model": "fine-tuned on piano", **accuracy(y, predict(model, x, device))},
        ]).round(3)
        print(f"\n{split} ({len(x)} clips)\n{results.to_string(index=False)}")
        if split == "test" and not args.smoke:
            results.to_csv("results/piano_classifier.csv", index=False)
