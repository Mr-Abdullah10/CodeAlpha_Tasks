import os
import numpy as np
import librosa
import sounddevice as sd
from scipy.io.wavfile import write
from tensorflow.keras.models import load_model

# 1. Configuration
MODEL_PATH = "model/emotion_model.keras"
SAMPLE_RATE = 22050
DURATION = 3  # Seconds to record

# 2. Load the Saved Model
if not os.path.exists(MODEL_PATH):
    print("❌ Error: Model file not found! Run main.py first to generate it.")
    exit()

print("Loading model... (this takes 2 seconds)")
model = load_model(MODEL_PATH)
print("✅ Model Loaded!")

# Define Labels (Must match the order from training)
# Based on TESS dataset standard alphabetical order
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

def extract_mfcc(file_path):
    # We need this helper function to process audio exactly like training
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)
    if len(audio) < SAMPLE_RATE * DURATION:
        padding = (SAMPLE_RATE * DURATION) - len(audio)
        audio = np.pad(audio, (0, padding), 'constant')
    else:
        audio = audio[:SAMPLE_RATE * DURATION]
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    return np.mean(mfccs.T, axis=0)

def predict_mic():
    print("\n--- 🎤 Live Emotion Recognition ---")
    print("Get ready... Recording in 2 seconds...")
    sd.sleep(2000)
    
    print("🔴 SPEAK NOW! (3 Seconds)")
    my_recording = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()
    print("✅ Recording Stopped.")
    
    # Save temp file
    filename = "temp_voice.wav"
    write(filename, SAMPLE_RATE, my_recording)
    
    # Process
    features = extract_mfcc(filename)
    if features is not None:
        # Reshape (1, 40, 1)
        features = np.expand_dims(features, axis=0)
        features = np.expand_dims(features, axis=2)
        
        # Predict
        prediction = model.predict(features, verbose=0)
        predicted_index = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        
        emotion = EMOTIONS[predicted_index].upper()
        
        print(f"\n🔮 Prediction: {emotion}")
        print(f"📊 Confidence: {confidence:.2f}%")
        
        # Cleanup
        if os.path.exists(filename):
            os.remove(filename)
    else:
        print("Could not process audio.")

# Run the test
if __name__ == "__main__":
    while True:
        predict_mic()
        cont = input("\nTry again? (y/n): ")
        if cont.lower() != 'y':
            break
