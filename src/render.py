import shutil
import subprocess
from pathlib import Path

def find_tools():
    """Find FluidSynth and the piano sound, on the web host or on the laptop."""
    synth = shutil.which("fluidsynth")
    if synth is None:
        synth = next(Path("tools").rglob("fluidsynth.exe"), None)
    font = Path("/usr/share/sounds/sf2/FluidR3_GM.sf2")
    if not font.exists():
        font = next(Path("tools").rglob("FluidR3_GM.sf2"), None)
    return synth, font

def render(synth, font, midi_path, wav_path):
    """Play a MIDI file with FluidSynth and save the sound as a WAV."""
    subprocess.run([str(synth), "-ni", "-g", "1.0", "-F", str(wav_path), "-r", "44100",
                    str(font), str(midi_path)], check=True, capture_output=True)
