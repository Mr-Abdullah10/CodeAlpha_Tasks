import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, utils

print("Loading EMNIST Balanced dataset from CSV files... (This might take a minute)")

train_data = pd.read_csv('emnist-balanced-train.csv', header=None)
test_data = pd.read_csv('emnist-balanced-test.csv', header=None)

y_train = train_data.iloc[:, 0].values
y_test = test_data.iloc[:, 0].values

X_train = train_data.iloc[:, 1:].values
X_test = test_data.iloc[:, 1:].values

print(f"Loaded {X_train.shape[0]} training samples and {X_test.shape[0]} testing samples.")

X_train = X_train.reshape(-1, 28, 28)
X_test = X_test.reshape(-1, 28, 28)

print("Fixing image rotation...")
X_train = np.array([img.T for img in X_train])
X_test = np.array([img.T for img in X_test])

X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

X_train = np.expand_dims(X_train, axis=-1)
X_test = np.expand_dims(X_test, axis=-1)

y_train = utils.to_categorical(y_train, 47)
y_test = utils.to_categorical(y_test, 47)

print(f"Final Training data shape: {X_train.shape}")

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation='relu'), 
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(47, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

print("\nTraining EMNIST Model... (This will take a few minutes)")
history = model.fit(X_train, y_train, epochs=10, batch_size=128, validation_data=(X_test, y_test))

model.save("emnist_model.keras")
print("✅ Model saved as 'emnist_model.keras'")

plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('EMNIST Model Accuracy')
plt.legend()
plt.savefig('emnist_accuracy.png')
print("✅ Saved accuracy plot.")