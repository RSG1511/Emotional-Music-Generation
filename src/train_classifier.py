import argparse
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from src.baseline import score
from src.classifier import EmotionCNN

SPLIT_FILE = Path("splits/deam.csv")
TARGETS = ["valence", "arousal"]
CROP = 431                 # columns in 10 seconds
CROPS_PER_SONG = 4         # random crops taken from each song in one epoch
BATCH = 32
PATIENCE = 8               # stop after this many epochs without improvement

def load_split(df, split, folder, limit=None):
    rows = df[df["split"] == split][:limit]
    grids = [np.load(folder / f"{song_id}.npy") for song_id in rows["song_id"]]
    return grids, rows[TARGETS].to_numpy(dtype=np.float32)

def random_crop(grid, rng):
    start = rng.integers(0, grid.shape[1] - CROP + 1)
    return grid[:, start:start + CROP].astype(np.float32)

def mask(crop, rng, fill):
    """Hide a random band of pitches and a random stretch of time."""
    height = rng.integers(0, 17)
    top = rng.integers(0, crop.shape[0] - height + 1)
    crop[top:top + height, :] = fill
    width = rng.integers(0, 41)
    left = rng.integers(0, crop.shape[1] - width + 1)
    crop[:, left:left + width] = fill
    return crop

def train_epoch(model, optimizer, grids, labels, rng, device):
    model.train()
    fill = model.mean.item()
    order = rng.permutation(np.repeat(np.arange(len(grids)), CROPS_PER_SONG))
    losses = []
    for i in range(0, len(order), BATCH):
        songs = order[i:i + BATCH]
        x = np.stack([mask(random_crop(grids[s], rng), rng, fill) for s in songs])
        predicted = model(torch.from_numpy(x).to(device))
        loss = nn.functional.mse_loss(predicted, torch.from_numpy(labels[songs]).to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return np.mean(losses)

@torch.no_grad()
def predict(model, grids, device):
    """Average the predictions of 4 evenly spaced crops of each song."""
    model.eval()
    results = []
    for grid in grids:
        starts = np.linspace(0, grid.shape[1] - CROP, 4).astype(int)
        x = np.stack([grid[:, s:s + CROP] for s in starts]).astype(np.float32)
        results.append(model(torch.from_numpy(x).to(device)).mean(dim=0).cpu().numpy())
    return np.stack(results)

def report(labels, predicted, model_name):
    rows = [{"target": name, "model": model_name, **score(labels[:, i], predicted[:, i])}
            for i, name in enumerate(TARGETS)]
    return pd.DataFrame(rows).round(3)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/deam"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/classifier.pt"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--smoke", action="store_true", help="tiny run to catch bugs")
    parser.add_argument("--test", action="store_true", help="final score on the test songs")
    args = parser.parse_args()
    limit = 32 if args.smoke else None
    epochs = 2 if args.smoke else args.epochs

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(SPLIT_FILE)
    train_x, train_y = load_split(df, "train", args.data, limit)
    val_x, val_y = load_split(df, "val", args.data, limit)
    print(f"{device}: {len(train_x)} train songs, {len(val_x)} validation songs")

    sample = np.concatenate([g[:, ::20] for g in train_x], axis=1).astype(np.float32)
    model = EmotionCNN(sample.mean(), sample.std()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.3, patience=3)

    best_loss, best_weights, waited = np.inf, None, 0
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, optimizer, train_x, train_y, rng, device)
        val_loss = np.mean((predict(model, val_x, device) - val_y) ** 2)
        scheduler.step(val_loss)
        print(f"epoch {epoch:2d}  train {train_loss:.4f}  val {val_loss:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_weights, waited = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited == PATIENCE:
                break

    model.load_state_dict(best_weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_weights, args.out)
    print("validation\n", report(val_y, predict(model, val_x, device), "cnn").to_string(index=False))
    if args.test:
        test_x, test_y = load_split(df, "test", args.data, limit)
        results = report(test_y, predict(model, test_x, device), "cnn")
        print("test\n", results.to_string(index=False))
        if not args.smoke:
            Path("results").mkdir(exist_ok=True)
            results.to_csv("results/cnn.csv", index=False)
