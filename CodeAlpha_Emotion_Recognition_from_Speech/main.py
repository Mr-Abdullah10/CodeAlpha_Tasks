import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import librosa
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, Dropout, Input

DATASET_PATH = "dataset/"
SAMPLE_RATE = 22050
DURATION = 3

def extract_mfcc(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)
        
        if len(audio) < SAMPLE_RATE * DURATION:
            padding = (SAMPLE_RATE * DURATION) - len(audio)
            audio = np.pad(audio, (0, padding), 'constant')
        else:
            audio = audio[:SAMPLE_RATE * DURATION]
            
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        return np.mean(mfccs.T, axis=0)
    except Exception as e:
        print(f"Error parsing file: {file_path}")
        return None

print("Loading dataset and extracting features... (This may take 2-3 minutes)")
data = []
labels = []

for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        if file.endswith(".wav"):
            file_path = os.path.join(root, file)
            folder_name = os.path.basename(root)
            
            emotion = folder_name.split('_')[-1].lower()
            
            features = extract_mfcc(file_path)
            
            if features is not None:
                data.append(features)
                labels.append(emotion)

print(f"Successfully processed {len(data)} audio files.")

df = pd.DataFrame(data)
df['label'] = labels

X = df.drop('label', axis=1).values
y = df['label'].values

encoder = LabelEncoder()
y = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_train = np.expand_dims(X_train, axis=2)
X_test = np.expand_dims(X_test, axis=2)

model = Sequential([
    Input(shape=(X_train.shape[1], 1)),
    
    Conv1D(64, kernel_size=3, activation='relu'),
    MaxPooling1D(pool_size=2),
    Dropout(0.2),
    
    Conv1D(128, kernel_size=3, activation='relu'),
    MaxPooling1D(pool_size=2),
    Dropout(0.2),
    
    Flatten(),
    
    Dense(128, activation='relu'),
    Dropout(0.3),
    
    Dense(len(np.unique(y)), activation='softmax') 
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

print("\nTraining Neural Network...")
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test), verbose=1)

plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('accuracy_plot.png')
print("Saved accuracy_plot.png")

y_pred = np.argmax(model.predict(X_test), axis=1)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', 
            xticklabels=encoder.classes_, yticklabels=encoder.classes_)
plt.title('Confusion Matrix: Emotion Recognition')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix.png')
print("Saved confusion_matrix.png")

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

model.save("emotion_model.keras")
print("✅ Model saved successfully as 'emotion_model.keras'")