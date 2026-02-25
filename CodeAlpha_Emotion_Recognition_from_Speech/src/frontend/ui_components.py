import streamlit as st


def apply_custom_css():
    """Injects enhanced CSS: glowing mic, styled bubbles, smooth animations."""
    custom_css = """
    <style>
        /* ── Title ── */
        h1 {
            text-align: center;
            color: #4CAF50;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            text-shadow: 0px 4px 15px rgba(76, 175, 80, 0.5);
            padding-bottom: 10px;
        }

        /* ── Chat bubbles ── */
        [data-testid="stChatMessage"] {
            background-color: #1a1a2e;
            border-radius: 16px;
            padding: 14px 18px;
            margin-bottom: 10px;
            box-shadow: 0px 4px 12px rgba(0, 0, 0, 0.3);
            border-left: 4px solid #4CAF50;
            transition: transform 0.2s ease;
        }
        [data-testid="stChatMessage"]:hover {
            transform: translateX(3px);
        }

        /* ── Microphone widget: glowing pulse animation ── */
        [data-testid="stAudioInput"] {
            border: 2px solid #4CAF50 !important;
            border-radius: 16px !important;
            padding: 12px !important;
            background: rgba(76, 175, 80, 0.05) !important;
            animation: mic-pulse 2.5s ease-in-out infinite !important;
        }
        @keyframes mic-pulse {
            0%, 100% { box-shadow: 0 0 12px rgba(76, 175, 80, 0.3); }
            50%       { box-shadow: 0 0 28px rgba(76, 175, 80, 0.65); }
        }

        /* ── Sidebar ── */
        [data-testid="stSidebar"] {
            background-color: #0f0f1a;
            border-right: 1px solid #1e1e3a;
        }

        /* ── Spinner text ── */
        .stSpinner > div {
            color: #4CAF50 !important;
        }

        /* ── General text ── */
        body, p, div {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)


def trigger_emotion_ui(emotion):
    """
    Shows a styled emotion badge and triggers visual effects
    based on the user's detected emotion.
    """
    emotion_upper = emotion.upper()

    # Define emotion metadata: (emoji, color, message, show_balloons)
    emotion_config = {
        "HAPPY":           ("😊", "#22c55e", "The AI senses you are feeling Happy! Keep that great energy up!", True),
        "PLEASANTSURPRISE":("🎉", "#22c55e", "The AI senses a pleasant surprise! That's wonderful!", True),
        "ANGRY":           ("😠", "#ef4444", "The AI senses some frustration. Take a deep breath — the assistant is here to help.", False),
        "DISGUST":         ("😤", "#f97316", "The AI senses you might be feeling uneasy. Let's work through this together.", False),
        "SAD":             ("💙", "#60a5fa", "The AI senses you might be feeling down. You're in a safe space here.", False),
        "FEAR":            ("😨", "#a78bfa", "The AI senses you might feel overwhelmed. It's okay — you are safe.", False),
        "NEUTRAL":         ("😐", "#94a3b8", "Baseline emotion detected. Ready to assist!", False),
    }

    emoji, color, message, show_balloons = emotion_config.get(
        emotion_upper, ("🎭", "#94a3b8", f"Detected emotion: {emotion}", False)
    )

    # Show styled emotion badge
    badge_html = f"""
    <div style="
        background: {color}18;
        border-left: 4px solid {color};
        border-radius: 8px;
        padding: 10px 16px;
        margin: 6px 0 10px 0;
        font-size: 14px;
        color: {color};
        font-family: 'Segoe UI', sans-serif;
    ">
        {emoji} <strong>Emotion Detected: {emotion.title()}</strong><br>
        <span style="color: #94a3b8; font-size: 12px;">{message}</span>
    </div>
    """
    st.markdown(badge_html, unsafe_allow_html=True)

    if show_balloons:
        st.balloons()