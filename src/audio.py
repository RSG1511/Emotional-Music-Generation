import numpy as np
import librosa

RATE = 22050
N_FFT = 2048          
HOP = 512
BANDS = 128

def load_audio(path, duration=None):
    y, rate = librosa.load(path, sr=RATE, duration=duration)     
    return y

def normalise(y, target=0.1):
    rms =np.sqrt(np.mean(y**2))                                               
    if rms == 0:
        return y
    return y * (target / rms)

def log_mel(y):
    mel = librosa.feature.melspectrogram(
        y=y, sr=RATE, n_fft=N_FFT, hop_length=HOP, n_mels=BANDS)
    mel_db =librosa.power_to_db(mel, ref=1.0)                        
    return mel_db.astype(np.float32)

if __name__ == "__main__":
    for song in [745, 343]:
        path = f"data/raw/DEAM/DEAM_audio/MEMD_audio/{song}.mp3"
        y = load_audio(path, duration=10)
        grid = log_mel(normalise(y))
        print(song, grid.shape, grid.min(), grid.max())