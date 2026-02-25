import os
import base64
import time
import streamlit as st
from gtts import gTTS


def generate_audio(text, lang_code='en', output_path=None):
    """
    Converts text to speech using gTTS and saves to an ABSOLUTE path.
    Returns the absolute path to the saved .mp3 file.
    """
    if output_path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(base_dir, "..", ".."))
        output_path = os.path.join(project_root, "ai_response.mp3")

    try:
        tts = gTTS(text=text, lang=lang_code, slow=False)
        tts.save(output_path)
        print(f"[TTS] Audio saved to: {output_path} ({os.path.getsize(output_path)} bytes)")
        return output_path
    except Exception as e:
        print(f"[TTS ERROR] Failed to generate audio: {e}")
        st.error(f"Voice generation failed: {e}")
        return None


def estimate_audio_duration(text):
    """
    Estimates how many seconds it will take to read the text aloud.
    gTTS speaks at ~150 words per minute.
    Adds 1.5s buffer to ensure audio finishes before rerun.
    """
    word_count = len(text.split())
    seconds = (word_count / 150) * 60
    return round(seconds + 1.5, 1)


def autoplay_audio(file_path, response_text=""):
    """
    Plays audio via base64 HTML autoplay injection.
    Blocks with a progress bar for the estimated audio duration
    so st.rerun() doesn't fire before the audio finishes.
    """
    if not file_path or not os.path.exists(file_path):
        st.warning(f"Audio file not found: {file_path}")
        return

    file_size = os.path.getsize(file_path)
    print(f"[TTS] Playing audio: {file_path} ({file_size} bytes)")

    if file_size < 100:
        st.warning("Audio file is empty - TTS may have failed.")
        return

    with open(file_path, "rb") as f:
        audio_bytes = f.read()

    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

    # Inject autoplay audio tag
    autoplay_html = f"""
    <audio autoplay>
        <source src="data:audio/mp3;base64,{audio_b64}" type="audio/mp3">
    </audio>
    """
    st.markdown(autoplay_html, unsafe_allow_html=True)

    # Also show manual player as fallback
    st.audio(audio_bytes, format="audio/mp3")

    # Block rerun until audio has finished playing
    duration = estimate_audio_duration(response_text) if response_text else 4.0
    print(f"[TTS] Waiting {duration}s for audio to finish...")

    with st.empty():
        steps = int(duration * 10)  # update every 0.1s
        for i in range(steps):
            remaining = round(duration - (i * 0.1), 1)
            st.caption(f"🔊 Playing response... ({remaining}s)")
            time.sleep(0.1)
        st.caption("✅ Done speaking.")