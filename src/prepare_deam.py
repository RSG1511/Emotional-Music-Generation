from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from src.audio import load_audio, normalise, log_mel

AUDIO = Path("data/raw/DEAM/DEAM_audio/MEMD_audio")
LABELS = Path("data/raw/DEAM/DEAM_Annotations/annotations/"
              "annotations averaged per song/song_level/"
              "static_annotations_averaged_songs_1_2000.csv")
OUT = Path("data/processed/deam")
SPLIT_FILE = Path("splits/deam.csv")
LIMIT =None                    

def load_labels():
    df = pd.read_csv(LABELS)
    df.columns = df.columns.str.strip()                     
    df["valence"] = (df["valence_mean"] - 5) / 4         
    df["arousal"] = (df["arousal_mean"] - 5) / 4
    return df[["song_id", "valence", "arousal"]]

def add_split(df):
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)   
    train_end = int(0.70 * len(df))                        
    val_end = int(0.85 * len(df))                          
    df["split"] = "test"
    df.loc[:train_end - 1, "split"] = "train"
    df.loc[train_end:val_end - 1, "split"] = "val"
    return df

def convert(song_id):
    y = load_audio(AUDIO / f"{song_id}.mp3")
    grid = log_mel(normalise(y))
    np.save(OUT / f"{song_id}.npy", grid.astype(np.float16))

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.parent.mkdir(exist_ok=True)
    df = add_split(load_labels())
    df.to_csv(SPLIT_FILE, index=False)
    print(len(df), df["split"].value_counts().to_dict())
    print(df[["valence", "arousal"]].agg(["min", "max"]))
    for song_id in tqdm(df["song_id"][:LIMIT]):
        convert(song_id)
