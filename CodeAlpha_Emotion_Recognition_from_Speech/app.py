import os
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from src.backend.ml_engine import load_emotion_model, predict_emotion
from src.backend.audio_processor import transcribe_audio
from src.backend.ai_agent import get_ai_response
from src.backend.tts_engine import generate_audio, autoplay_audio
from src.frontend.ui_components import apply_custom_css, trigger_emotion_ui

# ==========================================
# 0. App Configuration
# ==========================================
st.set_page_config(page_title="Global Empathetic AI", page_icon="🌍", layout="wide")
apply_custom_css()

# ⚠️  PASTE YOUR GROQ API KEY HERE
# Get it free at: https://console.groq.com → API Keys → Create API Key
os.environ["GROQ_API_KEY"] = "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"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMP_AUDIO_PATH = os.path.join(BASE_DIR, "temp_audio.wav")

@st.cache_resource
def get_model():
    return load_emotion_model()

emotion_model = get_model()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "emotion_history" not in st.session_state:
    st.session_state.emotion_history = []
if "mic_key" not in st.session_state:
    st.session_state.mic_key = 0

# ==========================================
# 1. Sidebar
# ==========================================
with st.sidebar:
    st.header("🌍 Language Settings")
    lang_choice = st.selectbox(
        "Select your spoken language:",
        ["English", "Urdu", "German", "Italian"]
    )
    lang_map = {
        "English": {"stt": "en-US", "tts": "en"},
        "Urdu":    {"stt": "ur-PK", "tts": "ur"},
        "German":  {"stt": "de-DE", "tts": "de"},
        "Italian": {"stt": "it-IT", "tts": "it"},
    }
    stt_code = lang_map[lang_choice]["stt"]
    tts_code = lang_map[lang_choice]["tts"]

    st.markdown("---")
    st.header("📊 Live Emotion Analytics")
    if st.session_state.emotion_history:
        import pandas as pd
        df = pd.DataFrame({
            "Turn": range(1, len(st.session_state.emotion_history) + 1),
            "Mood Score": st.session_state.emotion_history
        })
        st.bar_chart(df.set_index("Turn"))
        st.caption("Score: -1.0 = Very Negative  |  +1.0 = Very Positive")
    else:
        st.info("Start speaking to see your emotion analytics!")

# ==========================================
# 2. Main UI
# ==========================================
st.title("🌍 Global Empathetic Voice Assistant")
st.write("An AI that listens to your feelings and speaks your language.")
st.markdown("---")

for msg in st.session_state.chat_history:
    if isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.write(msg.content)
    elif isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)

audio_bytes = st.audio_input(
    "Click the microphone to speak:",
    key=f"mic_{st.session_state.mic_key}"
)

# ==========================================
# 3. Pipeline
# ==========================================
if audio_bytes:
    st.markdown("---")

    # Step 1: Save audio
    with open(TEMP_AUDIO_PATH, "wb") as f:
        f.write(audio_bytes.getbuffer())

    file_size = os.path.getsize(TEMP_AUDIO_PATH)
    if file_size < 500:
        st.error("Recording too short. Please try again!")
        st.stop()

    # Step 2: Transcribe
    with st.spinner(f"Listening in {lang_choice}..."):
        user_text = transcribe_audio(TEMP_AUDIO_PATH, language_code=stt_code)

    if not user_text:
        st.error("Could not understand audio. Please speak clearly and try again!")
        st.stop()

    # Step 3: Emotion detection
    with st.spinner("Analysing your emotion..."):
        emotion = predict_emotion(emotion_model, TEMP_AUDIO_PATH)

    score_map = {
        "ANGRY": -1.0, "DISGUST": -1.0, "FEAR": -0.5,
        "SAD": -0.5, "NEUTRAL": 0.0, "PLEASANTSURPRISE": 0.5, "HAPPY": 1.0
    }
    st.session_state.emotion_history.append(score_map.get(emotion.upper(), 0.0))

    with st.chat_message("user"):
        st.write(f"*{user_text}*")
        trigger_emotion_ui(emotion)

    # Step 4: AI response — must be inside st.chat_message for streaming
    with st.chat_message("assistant"):
        response = get_ai_response(
            user_text,
            emotion,
            st.session_state.chat_history,
            target_language=lang_choice
        )

    # Step 5: TTS + autoplay (blocks until audio finishes)
    if response:
        with st.spinner("Generating voice..."):
            audio_file_path = generate_audio(response, lang_code=tts_code)
        autoplay_audio(audio_file_path, response)   # positional args - no keyword

    # Step 6: Save history and reset mic
    st.session_state.chat_history.append(HumanMessage(content=user_text))
    st.session_state.chat_history.append(AIMessage(content=response))
    st.session_state.mic_key += 1
    st.rerun()