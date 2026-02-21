import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

LABELS = {
    0: '0', 1: '1', 2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
    10: 'A', 11: 'B', 12: 'C', 13: 'D', 14: 'E', 15: 'F', 16: 'G', 17: 'H', 18: 'I', 19: 'J',
    20: 'K', 21: 'L', 22: 'M', 23: 'N', 24: 'O', 25: 'P', 26: 'Q', 27: 'R', 28: 'S', 29: 'T',
    30: 'U', 31: 'V', 32: 'W', 33: 'X', 34: 'Y', 35: 'Z',
    36: 'a', 37: 'b', 38: 'd', 39: 'e', 40: 'f', 41: 'g', 42: 'h', 43: 'n', 44: 'q', 45: 'r', 46: 't'
}

print("Loading test data...")
test_data = pd.read_csv('emnist-balanced-test.csv', header=None)

y_test_labels = test_data.iloc[:, 0].values
X_test = test_data.iloc[:, 1:].values.reshape(-1, 28, 28)

X_test = np.array([img.T for img in X_test])
X_test = X_test.astype('float32') / 255.0

print("Loading trained model...")
model = load_model("model/emnist_model.keras")

print("Generating prediction grid...")
indices = np.random.choice(len(X_test), 15, replace=False)

plt.figure(figsize=(12, 8))
for i, idx in enumerate(indices):
    img = X_test[idx]
    true_label = LABELS[y_test_labels[idx]]
    
    pred = model.predict(img.reshape(1, 28, 28, 1), verbose=0)
    pred_label = LABELS[np.argmax(pred)]
    
    plt.subplot(3, 5, i+1)
    plt.imshow(img, cmap='gray_r')
    
    color = 'green' if true_label == pred_label else 'red'
    plt.title(f"True: {true_label}\nPred: {pred_label}", color=color, fontsize=14)
    plt.axis('off')

plt.tight_layout()
plt.savefig('images/emnist_predictions.png')
print("✅ Graph saved successfully as 'images/emnist_predictions.png'!")