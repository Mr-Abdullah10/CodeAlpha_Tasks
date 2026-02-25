# 🌍 Global Empathetic Voice Assistant

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Framework-FF4B4B.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00.svg)
![Groq](https://img.shields.io/badge/Groq-Llama_3.3-f55036.svg)

## 📌 Overview
Traditional AI chatbots are highly capable, but they often lack a crucial human element: **Empathy**. They process *what* a user says, but fail to understand *how* the user is feeling. 

This project bridges that gap. The **Global Empathetic Voice Assistant** is a real-time, context-aware AI agent that listens to raw audio, detects the user's emotional state using a custom-trained Convolutional Neural Network (CNN), and generates a highly empathetic, spoken response in the user's native language. 

## ✨ Key Features
* **Real-Time Emotion Recognition:** Analyzes raw audio waveforms (using Librosa & MFCCs) to classify the user's mood (Happy, Sad, Angry, Fear, Neutral, etc.).
* **Empathetic AI Agent:** Utilizes Groq's Llama 3.3-70b via LangChain to dynamically adjust its conversational tone based on the detected emotion.
* **Multilingual Voice Support:** Natively processes and speaks in English, Urdu, German, and Italian, making it a truly global application.
* **Conversational Memory:** Maintains context across the conversation, remembering user details and past emotional states.
* **Live Analytics Dashboard:** Visually tracks the user's "Emotional Journey" in real-time on a dynamic line chart.
* **Responsive UI:** Features custom CSS, glowing recording animations, and dynamic visual reactions (e.g., on-screen balloons for happy emotions).

## 🛠️ Tech Stack
* **Frontend & Full-Stack:** Streamlit, Custom HTML/CSS
* **Deep Learning (CNN):** TensorFlow / Keras
* **Generative AI:** Groq API (Llama 3.3), LangChain
* **Audio Processing:** Google Speech Recognition (STT), gTTS (Text-to-Speech), Librosa

## 📂 Modular Architecture
The application is built with a production-ready, modular architecture to separate the frontend UI from the backend machine learning and AI logic:

```text
📁 CodeAlpha_Emotion_Recognition_from_Speech
│
├── 📁 model/                  # Contains the trained CNN (.keras)
├── 📁 src/                    
│   ├── 📁 backend/            # Core logical processing
│   │   ├── ai_agent.py        # LangChain & Groq orchestration
│   │   ├── audio_processor.py # Speech-to-Text & microphone handling
│   │   ├── ml_engine.py       # CNN loading & emotion prediction
│   │   └── tts_engine.py      # Text-to-Speech generation
│   │
│   └── 📁 frontend/           # UI and visual components
│       └── ui_components.py   # Custom CSS and dynamic visual reactions
│
├── app.py                     # Main Streamlit runner
├── requirements.txt           # Python dependencies
└── .gitignore                 # Excludes raw datasets and local cache

```

## 🚀 How to Run Locally

**1. Clone the repository**

```bash
git clone [https://github.com/yourusername/Global-Empathetic-Voice-Assistant.git](https://github.com/yourusername/Global-Empathetic-Voice-Assistant.git)
cd Global-Empathetic-Voice-Assistant

```

**2. Install dependencies**

```bash
pip install -r requirements.txt

```

**3. Set up your API Key**
You will need a free API key from Groq or Google Gemini.
Set it as an environment variable or place it directly in `app.py` (for local testing only):

```python
os.environ["GROQ_API_KEY"] = "your_api_key_here"

```

**4. Run the application**

```bash
streamlit run app.py

```

## 🧠 Challenges & Real-World Learnings

Building this full-stack AI application required solving several complex engineering challenges:

* **Browser Autoplay Restrictions:** Modern browsers block automated audio playback. I bypassed this by encoding the generated TTS audio into a `base64` string and injecting it via raw HTML.
* **UI State Management:** Resolved the infamous Streamlit "infinite rerun loop" by dynamically hashing audio files and utilizing session-state widget keys to force the microphone to clear its cache after every turn.
* **Model Inference Speed:** Migrated the LLM backend to Groq's Llama 3.3 to reduce inference latency, allowing for near-instant, real-time voice conversations.

## 👨‍💻 Author

**Abdullah Ahsan** Computer Science Graduate | AI & Machine Learning Enthusiast

