import argparse
from pathlib import Path
import torch
from src.audio import load_audio, normalise, log_mel
from src.classifier import EmotionCNN

WEIGHTS = Path("weights/classifier.pt")

def load_classifier(path=WEIGHTS):
    model = EmotionCNN()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()                       # switch off dropout, so results are repeatable
    return model

@torch.no_grad()                       # we are only predicting, not training
def score_audio(model, y):
    """Sound at 22,050 Hz -> (valence, arousal), each roughly -1 to 1."""
    grid = log_mel(normalise(y))
    batch = torch.from_numpy(grid).unsqueeze(0)      # the CNN expects a batch: (1, 128, time)
    valence, arousal = model(batch)[0].tolist()
    return valence, arousal

def mood_name(valence, arousal):
    if arousal >= 0:
        return "happy/energetic" if valence >= 0 else "tense/angry"
    return "calm" if valence >= 0 else "sad"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", help="any audio file, such as a .wav or .mp3")
    parser.add_argument("--seconds", type=float, help="score only the first part")
    args = parser.parse_args()

    valence, arousal = score_audio(load_classifier(), load_audio(args.file, args.seconds))
    print(f"valence {valence:+.2f}   arousal {arousal:+.2f}   -> {mood_name(valence, arousal)}")
