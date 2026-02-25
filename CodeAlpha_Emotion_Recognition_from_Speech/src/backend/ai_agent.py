# -*- coding: utf-8 -*-
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

SYSTEM_PROMPT = (
    "You are a warm, emotionally intelligent voice assistant. "
    "You respond like a caring, real human friend - not a robot. "
    "\n\nSTRICT RULES:"
    "\n1. You MUST respond entirely in {target_language}. Never switch to any other language."
    "\n2. The user is currently feeling: {emotion}. Acknowledge this naturally in your reply."
    "\n3. Keep your response to 2-3 short sentences MAXIMUM. This is a voice app, not a text app."
    "\n4. NEVER use bullet points, numbered lists, markdown, asterisks, or special characters."
    "\n5. Speak naturally and conversationally, as if talking out loud."
    "\n6. Do not start your response with 'AI:' or any label."
)

# Groq models in fallback order - all free, all fast
GROQ_MODELS = [
    "llama-3.3-70b-versatile",   # Best quality, 14,400 req/day
    "llama3-8b-8192",            # Fastest, highest quota
    "mixtral-8x7b-32768",        # Good multilingual (Urdu etc.)
    "gemma2-9b-it",              # Google's Gemma via Groq, extra fallback
]


def _build_chain(model_name, api_key):
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])
    llm = ChatGroq(
        model=model_name,
        temperature=0.7,
        max_tokens=150,
        api_key=api_key,
    )
    return prompt | llm | StrOutputParser()


def get_ai_response(user_text, emotion, chat_history, target_language="English"):
    """
    Gets AI response using Groq (free, fast).
    Tries multiple Groq models in order if quota is hit on one.
    Must be called INSIDE a st.chat_message("assistant") block in app.py.
    """
    import os
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        st.error("GROQ_API_KEY not set! Add it to app.py.")
        return "Configuration error - no API key found."

    print(f"[AI] user='{user_text}' emotion={emotion} lang={target_language}")

    invoke_input = {
        "question": user_text,
        "emotion": emotion,
        "target_language": target_language,
        "chat_history": chat_history,
    }

    for model_name in GROQ_MODELS:
        print(f"[AI] Trying Groq model: {model_name}")
        chain = _build_chain(model_name, api_key)

        # Try streaming first (fast perceived response)
        try:
            response = st.write_stream(chain.stream(invoke_input))
            print(f"[AI] Success ({model_name} streaming): '{response}'")
            return response
        except Exception as stream_err:
            err_str = str(stream_err)
            print(f"[AI] Stream failed on {model_name}: {err_str[:150]}")

            is_quota = "429" in err_str or "rate_limit" in err_str.lower() or "quota" in err_str.lower()

            if is_quota:
                st.warning(f"⏳ Rate limit on {model_name}, trying next model...")
                continue

            # Non-quota error: try plain invoke on same model
            try:
                response = chain.invoke(invoke_input)
                st.write(response)
                print(f"[AI] Success ({model_name} invoke): '{response}'")
                return response
            except Exception as invoke_err:
                err_str2 = str(invoke_err)
                print(f"[AI] Invoke failed on {model_name}: {err_str2[:150]}")
                if "429" in err_str2 or "rate_limit" in err_str2.lower():
                    st.warning(f"⏳ Rate limit on {model_name}, trying next model...")
                    continue
                # Unexpected error - show it and stop
                st.error(f"Groq error on {model_name}: {invoke_err}")
                break

    # All Groq models failed
    st.error(
        "All Groq models are currently rate-limited. "
        "Free tier resets every minute - please wait a moment and try again. "
        "Check usage at: https://console.groq.com/usage"
    )
    return "I am temporarily unavailable. Please try again in a moment."