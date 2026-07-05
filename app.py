import streamlit as st
from openai import OpenAI
import tempfile
import os
import subprocess
import math

# ---------------------------
#  Constants
# ---------------------------
MAX_CHARS = 4096  # OpenAI TTS limit per request

# ---------------------------
#  Core Functions
# ---------------------------
def text_to_speech(api_key: str, text: str, model: str, voice: str) -> str:
    """Generate speech from text using OpenAI TTS. Returns path to MP3 file."""
    client = OpenAI(api_key=api_key)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmpfile:
        response = client.audio.speech.create(model=model, voice=voice, input=text)
        response.stream_to_file(tmpfile.name)
        return tmpfile.name


def convert_audio_format(input_path: str, output_path: str, fmt: str):
    """Convert audio file to target format using ffmpeg."""
    codec_map = {
        "mp3": "libmp3lame",
        "opus": "libopus",
        "aac": "aac",
        "flac": "flac",
        "wav": "pcm_s16le",
    }
    codec = codec_map.get(fmt, "copy")
    subprocess.run(
        ["ffmpeg", "-i", input_path, "-c:a", codec, "-y", output_path],
        check=True,
        capture_output=True,
    )


def chunk_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """
    Split text into chunks of max_chars, breaking at sentence boundaries.
    Falls back to hard split if no sentence boundary is found.
    """
    chunks = []
    while len(text) > max_chars:
        # Try to break at last sentence boundary within limit
        split_at = text.rfind(". ", 0, max_chars)
        if split_at == -1:
            split_at = max_chars  # Hard split if no sentence boundary
        else:
            split_at += 1  # Include the period
        chunks.append(text[:split_at].strip())
        text = text[split_at:].strip()
    if text:
        chunks.append(text)
    return chunks


def merge_mp3_files(mp3_paths: list[str], output_path: str):
    """Concatenate multiple MP3 files into one using ffmpeg."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        for path in mp3_paths:
            f.write(f"file '{path}'\n")
        list_file = f.name
    subprocess.run(
        ["ffmpeg", "-f", "concat", "-safe", "0", "-i", list_file, "-c", "copy", "-y", output_path],
        check=True,
        capture_output=True,
    )
    os.remove(list_file)


def read_uploaded_file(uploaded_file) -> str:
    """Extract text from uploaded .txt file."""
    return uploaded_file.read().decode("utf-8")


def generate_speech_from_text(api_key, text, model, voice, audio_format):
    """
    Full pipeline: chunk text → generate speech per chunk → merge → convert.
    Returns path to final audio file.
    """
    chunks = chunk_text(text)
    mp3_paths = []

    progress = st.progress(0, text="Generating speech...")
    for i, chunk in enumerate(chunks):
        mp3_path = text_to_speech(api_key, chunk, model, voice)
        mp3_paths.append(mp3_path)
        progress.progress((i + 1) / len(chunks), text=f"Processing chunk {i+1}/{len(chunks)}...")

    # Merge chunks if multiple
    if len(mp3_paths) > 1:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as merged:
            merge_mp3_files(mp3_paths, merged.name)
            final_mp3 = merged.name
        for p in mp3_paths:
            os.remove(p)
    else:
        final_mp3 = mp3_paths[0]

    # Convert format if needed
    if audio_format != "mp3":
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{audio_format}") as out:
            convert_audio_format(final_mp3, out.name, audio_format)
            final_path = out.name
        os.remove(final_mp3)
    else:
        final_path = final_mp3

    progress.empty()
    return final_path, len(chunks)


# ---------------------------
#  Streamlit UI
# ---------------------------
st.set_page_config(page_title="Text to Speech Converter", layout="centered")

st.title("🔊 Text to Speech Converter")
st.caption("Powered by OpenAI TTS · Built by Waqas Akhtar")

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("OpenAI API Key", type="password",
                             help="Your key is never stored or sent anywhere except OpenAI.")
    model = st.selectbox("Model", ["tts-1", "tts-1-hd"],
                         help="tts-1 is faster; tts-1-hd is higher quality.")
    voice = st.selectbox("Voice", ["alloy", "echo", "fable", "onyx", "nova", "shimmer"])
    audio_format = st.selectbox("Output Format", ["mp3", "opus", "aac", "flac", "wav"])
    st.divider()
    st.markdown("**[GitHub: github.com/wa1995](https://github.com/wa1995)**")
    st.markdown("M.Sc. AI student @ BTU Cottbus")

# --- Input mode tabs ---
tab1, tab2 = st.tabs(["✏️ Type text", "📄 Upload file (.txt)"])

with tab1:
    user_input = st.text_area(
        "Enter text to convert",
        "Hello, welcome to the text to speech converter!",
        height=180,
    )
    char_count = len(user_input)
    chunks_needed = math.ceil(char_count / MAX_CHARS) if char_count > 0 else 1
    col1, col2 = st.columns(2)
    col1.caption(f"**{char_count:,}** characters")
    if char_count > MAX_CHARS:
        col2.caption(f"⚡ Will be split into **{chunks_needed} chunks** automatically")
    elif char_count > MAX_CHARS * 0.9:
        col2.warning(f"Approaching limit ({MAX_CHARS:,} chars)")
    convert_text = st.button("Convert", type="primary", key="btn_text")

    if convert_text:
        if not api_key:
            st.error("Enter your OpenAI API key in the sidebar.")
        elif not user_input.strip():
            st.error("Please enter some text.")
        else:
            try:
                final_path, n_chunks = generate_speech_from_text(
                    api_key, user_input, model, voice, audio_format
                )
                if n_chunks > 1:
                    st.info(f"Text was split into {n_chunks} chunks and merged automatically.")
                st.audio(open(final_path, "rb"), format=f"audio/{audio_format}")
                with open(final_path, "rb") as f:
                    st.download_button(
                        label=f"⬇ Download {audio_format.upper()}",
                        data=f,
                        file_name=f"speech.{audio_format}",
                        mime=f"audio/{audio_format}",
                    )
            except subprocess.CalledProcessError as e:
                st.error(f"ffmpeg error: {e.stderr.decode()}")
            except Exception as e:
                st.error(f"Error: {e}")

with tab2:
    uploaded_file = st.file_uploader("Upload a .txt file", type=["txt"])
    if uploaded_file:
        file_text = read_uploaded_file(uploaded_file)
        st.caption(f"**{len(file_text):,}** characters · "
                   f"**{math.ceil(len(file_text)/MAX_CHARS)}** chunk(s) needed")
        st.text_area("File preview (first 500 chars)", file_text[:500], height=120, disabled=True)

    convert_file = st.button("Convert file", type="primary", key="btn_file",
                              disabled=uploaded_file is None)

    if convert_file and uploaded_file:
        if not api_key:
            st.error("Enter your OpenAI API key in the sidebar.")
        else:
            try:
                final_path, n_chunks = generate_speech_from_text(
                    api_key, file_text, model, voice, audio_format
                )
                st.success(f"Done! Processed {n_chunks} chunk(s).")
                st.audio(open(final_path, "rb"), format=f"audio/{audio_format}")
                with open(final_path, "rb") as f:
                    st.download_button(
                        label=f"⬇ Download {audio_format.upper()}",
                        data=f,
                        file_name=f"{uploaded_file.name.rsplit('.', 1)[0]}_speech.{audio_format}",
                        mime=f"audio/{audio_format}",
                    )
            except subprocess.CalledProcessError as e:
                st.error(f"ffmpeg error: {e.stderr.decode()}")
            except Exception as e:
                st.error(f"Error: {e}")
