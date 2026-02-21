# Handwritten Character Recognition ✍️

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Library](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange)
![Task](https://img.shields.io/badge/CodeAlpha-Task%203-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Project Overview
This project is **Task 3** of the CodeAlpha Machine Learning Internship. The objective is to build a Deep Learning model capable of recognizing handwritten characters, extending beyond simple digits to include the full alphabet.

The project features a **Convolutional Neural Network (CNN)** trained on the **EMNIST Balanced dataset** (47 classes: 0-9, A-Z, a-z) and includes a custom interactive GUI that allows users to draw characters and receive real-time AI predictions.

## 📂 Dataset
Because the dataset is very large, the raw CSV files are not included in this repository. If you wish to train the model from scratch, you must download the dataset manually.
* **Source:** [EMNIST Dataset on Kaggle](https://www.kaggle.com/datasets/crawford/emnist)
* **Format:** `emnist-balanced-train.csv` and `emnist-balanced-test.csv`
* **Classes:** 47 distinct characters.

## 🛠️ Technologies Used
* **Python**: Core programming language.
* **TensorFlow / Keras**: For building and training the CNN model.
* **Tkinter & Pillow (PIL)**: For building the interactive drawing canvas.
* **NumPy & Pandas**: For data manipulation and CSV loading.
* **Matplotlib & Seaborn**: For high-resolution evaluation graphs.

## 📊 Results & Evaluation

### 1. Model Accuracy
The model was trained over multiple epochs, showing strong learning capability without severe overfitting.
![Accuracy Plot](images/emnist_accuracy.png)

### 2. Live Predictions
Testing the model on unseen data. Green labels indicate correct predictions, while red indicates misclassifications (often due to human-like confusion, such as 'O' vs '0').
![Predictions Grid](images/emnist_predictions.png)

### 3. Confusion Matrix
A high-resolution 47-class heatmap detailing exactly where the AI gets confused between visually similar characters.
![Confusion Matrix](images/emnist_confusion_matrix.png)

## 🚀 How to Run

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt

```

### Step 2: Run the Live Drawing App 🎨

You do not need the massive CSV datasets to test the AI! The trained model is already saved in the `model/` folder. Just run the GUI script:

```bash
python gui_char_recognizer.py

```

*Draw a letter or number on the black canvas and click "Predict" to see the AI's guess!*

*(Note: Ensure the script path points to `model/emnist_model.keras` depending on your current working directory).*

## 📬 Contact

* **Developer:** Abdullah Ahsan
* **LinkedIn:** [abdullah-ahsan10](https://www.google.com/search?q=https://www.linkedin.com/in/abdullah-ahsan10)
* **GitHub:** [Mr-Abdullah10](https://github.com/Mr-Abdullah10)

## 📜 License

This project is part of the **CodeAlpha Internship Program**.
