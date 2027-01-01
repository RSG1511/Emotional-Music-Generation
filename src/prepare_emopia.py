import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from src.audio import load_audio, normalise, log_mel
from src.render import find_tools, render

EMOPIA = Path("data/raw/EMOPIA/EMOPIA_2.2")
OUT = Path("data/processed/emopia")
SPLIT_FILE = Path("splits/emopia.csv")

def load_labels():
    df = pd.read_csv(EMOPIA / "label.csv").rename(columns={"ID": "clip_id", "4Q": "mood"})
    has_midi = [(EMOPIA / "midis" / f"{clip}.mid").exists() for clip in df["clip_id"]]
    df = df[has_midi].reset_index(drop=True)
    # "Q1_0vLPYiPN7qY_0" is clip 0 of song "0vLPYiPN7qY"
    df["song_id"] = df["clip_id"].str[3:].str.rsplit("_", n=1).str[0]
    return df[["clip_id", "song_id", "mood"]]

def add_split(df):
    """Give whole songs to one group: 70% train, 15% val, 15% test."""
    songs = np.sort(df["song_id"].unique())
    np.random.default_rng(42).shuffle(songs)
    train_end, val_end = int(0.70 * len(songs)), int(0.85 * len(songs))
    group = {song: "train" for song in songs[:train_end]}
    group.update({song: "val" for song in songs[train_end:val_end]})
    group.update({song: "test" for song in songs[val_end:]})
    df["split"] = df["song_id"].map(group)
    return df

def convert(clip_id):
    target = OUT / f"{clip_id}.npy"
    if target.exists():
        return
    synth, font = find_tools()
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "clip.wav"
        render(synth, font, EMOPIA / "midis" / f"{clip_id}.mid", wav)
        grid = log_mel(normalise(load_audio(wav)))
    np.save(target, grid.astype(np.float16))

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.parent.mkdir(exist_ok=True)
    df = add_split(load_labels())
    df.to_csv(SPLIT_FILE, index=False)
    print(len(df), "clips from", df["song_id"].nunique(), "songs")
    print(df.groupby(["split", "mood"]).size().unstack())
    with ThreadPoolExecutor(4) as pool:          # 4 clips at a time
        list(tqdm(pool.map(convert, df["clip_id"]), total=len(df)))
