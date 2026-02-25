import numpy as np
import librosa

# FIX: Import tensorflow first, then access keras through tf to avoid the
# PyTorch "__path__._path" RuntimeError caused by standalone keras conflicting with torch.
import tensorflow as tf
from tensorflow import keras  # Use tf.keras, NOT standalone 'import keras'

EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'PleasantSurprise', 'Sad']


def load_emotion_model(model_path="model/emotion_model.keras"):
    """
    Loads the Keras emotion classification model.
    Uses tf.keras to avoid conflicts with PyTorch installations.
    """
    try:
        model = keras.models.load_model(model_path)
        print(f"[ML] Emotion model loaded successfully from: {model_path}")
        return model
    except Exception as e:
        print(f"[ML ERROR] Failed to load emotion model: {e}")
        print("[ML] Will use NEUTRAL as fallback emotion.")
        return None


def predict_emotion(model, audio_path):
    """
    Predicts the emotion from an audio file.
    Returns the emotion label string (e.g. 'Happy', 'Sad').
    Falls back to 'Neutral' if model is unavailable or prediction fails.
    """
    # Graceful fallback if model failed to load
    if model is None:
        print("[ML] No model available, returning NEUTRAL.")
        return "Neutral"

    try:
        print(f"[ML] Extracting features from: {audio_path}")

        # Extract MFCC audio features
        y, sr_rate = librosa.load(audio_path, sr=22050)
        mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr_rate, n_mfcc=40).T, axis=0)

        # Reshape for model input: (1, 40, 1)
        mfccs = np.expand_dims(np.expand_dims(mfccs, axis=0), axis=-1)

        # Predict
        preds = model.predict(mfccs, verbose=0)
        predicted_label = EMOTIONS[np.argmax(preds)]

        print(f"[ML] Predicted emotion: {predicted_label} (confidence: {np.max(preds):.2f})")
        return predicted_label

    except Exception as e:
        print(f"[ML ERROR] Emotion prediction failed: {e}")
        return "Neutral"