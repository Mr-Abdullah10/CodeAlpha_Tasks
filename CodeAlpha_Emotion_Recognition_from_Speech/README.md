# Emotion Recognition from Speech 🗣️

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Library](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange)
![Task](https://img.shields.io/badge/CodeAlpha-Task%202-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Project Overview
This project is **Task** of the CodeAlpha Machine Learning Internship. The objective is to build a Deep Learning model capable of recognizing human emotions from audio speech files.

The project goes beyond static analysis by including a **Live Voice Prediction** feature, allowing users to record their voice and get real-time emotion feedback.

## 📂 Dataset
* **Source:** [Toronto Emotional Speech Set (TESS)](https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess)
* **Format:** `.wav` audio files.
* **Emotions:** Anger, Disgust, Fear, Happiness, Neutral, Sadness, Surprise.
* **Sample Rate:** 22,050 Hz.

## 🛠️ Technologies Used
* **Python**: Core programming language.
* **Librosa**: For audio analysis and feature extraction (MFCCs).
* **TensorFlow / Keras**: For building and training the CNN model.
* **SoundDevice & SciPy**: For real-time microphone recording.
* **Matplotlib & Seaborn**: For visualizing accuracy and confusion matrices.

## ⚙️ Methodology
1. **Feature Extraction:**
   * Loaded audio files using `librosa`.
   * Extracted **MFCCs (Mel-Frequency Cepstral Coefficients)** to represent the audio signal as a numerical feature matrix (fingerprint of the sound).
2. **Preprocessing:**
   * Normalized audio length to ensure consistent input shape.
   * Encoded emotion labels using `LabelEncoder`.
3. **Model Architecture:**
   * **1D Convolutional Neural Network (CNN):**
     * `Conv1D` layers to detect patterns in the MFCCs.
     * `MaxPooling1D` layers to downsample and reduce complexity.
     * `Dropout` layers to prevent overfitting.
     * `Dense` output layer with `Softmax` activation for multi-class classification.

## 📊 Results

### 1. Model Accuracy
The model achieves high accuracy on the validation set, demonstrating the effectiveness of MFCCs for speech emotion recognition.

![Accuracy Plot](accuracy_plot.png)

### 2. Confusion Matrix
The matrix below shows how well the model distinguishes between similar emotions (e.g., "Sad" vs. "Neutral").

![Confusion Matrix](confusion_matrix.png)

## 🚀 How to Run

### Step 1: Install Dependencies
```bash
pip install librosa tensorflow numpy pandas matplotlib seaborn scikit-learn sounddevice scipy

```

### Step 2: Train the Model

Run the main script to process the data, train the CNN, and save the model (`emotion_model.keras`).

```bash
python main.py

```

### Step 3: Live Voice Test 🎤

Once the model is trained, run this script to record your voice and predict your emotion in real-time!

```bash
python test_voice.py

```

## 📬 Contact

* **Developer:** Abdullah Ahsan
* **LinkedIn:** [abdullah-ahsan10](https://www.google.com/search?q=https://www.linkedin.com/in/abdullah-ahsan10)
* **GitHub:** [Mr-Abdullah10](https://github.com/Mr-Abdullah10)

## 📜 License

This project is part of the **CodeAlpha Internship Program**.
