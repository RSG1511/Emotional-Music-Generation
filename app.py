import torch
import shutil
from pathlib import Path
import streamlit as st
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