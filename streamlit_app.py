import torch
import shutil
from pathlib import Path
import streamlit as st
import pretty_midi
import subprocess
st.title("EMOTIONAL MUSIC GENERATION")
st.write(torch.__version__)
def find_tools():
    synth=shutil.which("fluidsynth")
    if synth is None:
        synth=next(Path("tools").rglob("fluidsynth.exe"), None)
    font=Path("/usr/share/sounds/sf2/FluidR3_GM.sf2")
    if not font.exists():
        font=next(Path("tools").rglob("FluidR3_GM.sf2"), None)
    return synth,font
synth,font=find_tools()
st.write(str(synth))
st.write(str(font))

def make_note(path):
    tune = pretty_midi.PrettyMIDI()               
    piano = pretty_midi.Instrument(program=0)   
    first = pretty_midi.Note(velocity=100, pitch=60, start=0, end=2.0)
    piano.notes.append(first)                    
    tune.instruments.append(piano)               
    tune.write(path)                      
    return (tune.get_end_time()) 
st.write(make_note("test.mid") )                  
def render(synth,font,midi_path,wav_path):
    subprocess.run([str(synth),"-ni","-g","1.0","-F",wav_path,"-r","44100",str(font),midi_path], check=True)
render(synth,font,"test.mid","test.wav")
st.audio("test.wav")
