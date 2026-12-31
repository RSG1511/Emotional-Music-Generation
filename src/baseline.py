from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GRIDS = Path("data/processed/deam")
SPLIT_FILE = Path("splits/deam.csv")
RESULTS = Path("results/baseline.csv")
TARGETS = ["valence", "arousal"]
ALPHAS = [1, 10, 100, 1000, 10000]     

def song_features(song_id):
    grid = np.load(GRIDS / f"{song_id}.npy").astype(np.float32)
    level = grid.mean(axis=1)         
    change = grid.std(axis=1)          
    return np.concatenate([level, change])

def score(true, predicted):
    error = true - predicted
    rmse = np.sqrt(np.mean(error ** 2))
    r2 = 1 - np.sum(error ** 2) / np.sum((true - true.mean()) ** 2)
    if np.isclose(predicted.std(), 0):   
        corr = np.nan
    else:
        corr = np.corrcoef(true, predicted)[0, 1]
    return {"rmse": rmse, "r2": r2, "corr": corr}

def fit_ridge(x_train, y_train, x_val, y_val):
    best_model, best_alpha, best_rmse = None, None, np.inf
    for alpha in ALPHAS:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(x_train, y_train)
        rmse = score(y_val, model.predict(x_val))["rmse"]
        if rmse < best_rmse:
            best_model, best_alpha, best_rmse = model, alpha, rmse
    return best_model, best_alpha

if __name__ == "__main__":
    df = pd.read_csv(SPLIT_FILE)
    x = np.stack([song_features(song_id) for song_id in df["song_id"]])
    train = (df["split"] == "train").to_numpy()
    val = (df["split"] == "val").to_numpy()
    test = (df["split"] == "test").to_numpy()

    rows = []
    for target in TARGETS:
        y = df[target].to_numpy()
        average = np.full(test.sum(), y[train].mean())
        ridge, alpha = fit_ridge(x[train], y[train], x[val], y[val])
        print(f"{target}: best alpha = {alpha}")
        rows.append({"target": target, "model": "average", **score(y[test], average)})
        rows.append({"target": target, "model": "ridge", **score(y[test], ridge.predict(x[test]))})

    results = pd.DataFrame(rows).round(3)
    RESULTS.parent.mkdir(exist_ok=True)
    results.to_csv(RESULTS, index=False)
    print(results.to_string(index=False))
