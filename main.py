import io
import os
import re
import glob
import tempfile
import subprocess
from typing import List, Tuple

import streamlit as st
from pydub import AudioSegment
from pydub.generators import Sine
import whisper


# Basic audio I/O helpers

def load_audio(uploaded_file, filename: str) -> AudioSegment:
    """Load an uploaded audio file into a PyDub AudioSegment."""
    uploaded_file.seek(0)
    ext = filename.split(".")[-1].lower()
    raw = uploaded_file.read()
    buf = io.BytesIO(raw)
    return AudioSegment.from_file(buf, format=ext)

    # Reads the uploaded file into memory and lets PyDub infer the format from the extension; returns a single AudioSegment


def save_wav(tmpdir: str, audio: AudioSegment) -> str:
    """Save an AudioSegment to a temporary WAV path for Whisper/Demucs."""
    path = os.path.join(tmpdir, "input.wav")
    audio.export(path, format="wav")
    return path

# converts each word into lowercase and strips punctuation for simple matching

_WORD_PAT = re.compile(r"[A-Za-z']+")  # simple word tokenizer

def normalize_words(s: str) -> List[str]:
    return [w.lower() for w in _WORD_PAT.findall(s)]


# locate starting and ending times for segments that contain banned words

def find_bad_intervals_from_segments(segments: List[dict], banned: List[str], pad_ms: int = 150) -> List[Tuple[int, int]]:
    """Return list of (start_ms, end_ms) for segments that contain any banned word."""
    banned_set = {b.strip().lower() for b in banned if b.strip()}
    intervals: List[Tuple[int, int]] = []
    for seg in segments:
        txt = seg.get("text", "")
        if not txt:
            continue
        words = set(normalize_words(txt))
        if words & banned_set:
            start_ms = int(seg.get("start", 0) * 1000) - pad_ms
            end_ms = int(seg.get("end", 0) * 1000) + pad_ms
            start_ms = max(start_ms, 0)
            if end_ms > start_ms:
                intervals.append((start_ms, end_ms))
    return merge_intervals(intervals)

# merge overlapping intervals into one

def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not intervals:
        return []
    intervals.sort()
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged

# Run whisper to break audio into segments and find bad-word intervals from each interval

def transcribe_bad_intervals(wav_path: str, banned: List[str], model_name: str = "base") -> List[Tuple[int, int]]:
    """Run Whisper and return coarse bad-word intervals with padding."""
    model = whisper.load_model(model_name)
    # Simpler, reliable settings for demo; no word-level timestamps
    result = model.transcribe(wav_path, verbose=False)
    segments = []
    for seg in result.get("segments", []):
        segments.append({"start": seg.get("start", 0.0), "end": seg.get("end", 0.0), "text": seg.get("text", "")})
    return find_bad_intervals_from_segments(segments, banned, pad_ms=150)


# iterate through intervals and replace with silence or bleep tone, and add each audio segment to output

def apply_intervals(audio: AudioSegment, intervals: List[Tuple[int, int]], mode: str = "mute", bleep_hz: int = 1000) -> AudioSegment:
    """Replace the intervals in `audio` with silence or a bleep tone (student-friendly)."""
    if not intervals:
        return audio

    out = AudioSegment.silent(duration=0, frame_rate=audio.frame_rate)
    cur = 0
    for s, e in intervals:
        s = max(0, min(s, len(audio)))
        e = max(0, min(e, len(audio)))
        if e <= s:
            continue
        # keep original part before interval
        out += audio[cur:s]
        dur = e - s
        if mode == "mute":
            repl = AudioSegment.silent(duration=dur, frame_rate=audio.frame_rate)
        else:
            repl = Sine(bleep_hz).to_audio_segment(duration=dur).apply_gain(-3)
        repl = repl.set_frame_rate(audio.frame_rate).set_channels(audio.channels).set_sample_width(audio.sample_width)
        out += repl
        cur = e
    if cur < len(audio):
        out += audio[cur:]
    return out


# Demucs integration from github implementation

def run_demucs(wav_path: str, out_dir: str) -> Tuple[str, str]:
    """
    Run Demucs to separate vocals & accompaniment.
    Returns (vocals_path, instrumental_path).
    """
    subprocess.run(
        ["demucs", wav_path, "-o", out_dir],
        check=True,
        capture_output=True
    )
 
    vocals_glob = glob.glob(os.path.join(out_dir, "**", "*vocals*.wav"), recursive=True)
    inst_glob = glob.glob(os.path.join(out_dir, "**", "*no_vocals*.wav"), recursive=True) or \
                glob.glob(os.path.join(out_dir, "**", "*accompaniment*.wav"), recursive=True) or \
                glob.glob(os.path.join(out_dir, "**", "*instrumental*.wav"), recursive=True)
    if not vocals_glob or not inst_glob:
        raise RuntimeError("Could not find Demucs stems. Check Demucs version/model output.")
    return vocals_glob[0], inst_glob[0]

# run only if demucs is selected to put vocals over instrumentals

def mix_tracks(vocals: AudioSegment, instrumental: AudioSegment) -> AudioSegment:
    """Overlay vocals onto instrumentals, trimming to minimum length."""
    length = min(len(vocals), len(instrumental))
    return instrumental[:length].overlay(vocals[:length])


st.set_page_config(page_title="Cleanify", page_icon="🎧", layout="centered")
st.title("🎧 Cleanify — Whisper + PyDub (optional Demucs)")
st.caption("Optional vocal isolation keeps background music while muting/bleeping explicit words.")

uploaded = st.file_uploader("Upload a song (wav/mp3/m4a)", type=["wav", "mp3", "m4a"])

col1, col2 = st.columns(2)
with col1:
    use_demucs = st.checkbox("Keep background music (use Demucs)", value=False)
with col2:
    replace_mode = st.selectbox("How to handle explicit words:", ["Mute", "Bleep"])

banned_default = "damn"
banned_text = st.text_input("Banned words (comma-separated):", value=banned_default)
banned_list = [w.strip() for w in banned_text.split(",") if w.strip()]

run_btn = st.button("Process")

if run_btn and uploaded is not None:
    try:
        with tempfile.TemporaryDirectory() as tmp:
            # Load and save a clean WAV for processing
            song = load_audio(uploaded, uploaded.name)
            wav_in = save_wav(tmp, song)

            # Find intervals to censor (150 ms padding baked in)
            bad_intervals = transcribe_bad_intervals(wav_in, banned_list, model_name="base")

            if use_demucs:
                # Separate stems
                vocals_path, inst_path = run_demucs(wav_in, tmp)
                vocals = AudioSegment.from_wav(vocals_path)
                inst = AudioSegment.from_wav(inst_path)

                # Censor only the vocals, then remix with instrumentals
                vocals_censored = apply_intervals(vocals, bad_intervals, mode="mute" if replace_mode=="Mute" else "bleep")
                final_audio = mix_tracks(vocals_censored, inst)
            else:
                # Simpler path: mute/bleep the whole track
                final_audio = apply_intervals(song, bad_intervals, mode="mute" if replace_mode=="Mute" else "bleep")

            # Export result to BytesIO as mp3 for easy download/preview
            out_buf = io.BytesIO()
            final_audio.export(out_buf, format="mp3", bitrate="192k")
            out_buf.seek(0)

            st.success("Done! Preview and download your cleaned track.")
            st.audio(out_buf, format="audio/mp3")
            st.download_button(
                "⬇️ Download cleaned file",
                data=out_buf.getvalue(),
                file_name=f"cleaned_{uploaded.name.rsplit('/',1)[-1].rsplit('.',1)[0]}.mp3",
                mime="audio/mp3",
            )

    except subprocess.CalledProcessError as e:
        st.error("Demucs failed to run. Make sure `demucs` is installed.")
        err = e.stderr.decode("utf-8", errors="ignore") if getattr(e, "stderr", None) else str(e)
        st.code(err)
    except Exception as e:
        st.error(f"Processing failed: {e}")
