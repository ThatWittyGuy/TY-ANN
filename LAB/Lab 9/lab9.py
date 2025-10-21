import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# XOR Input and Output Data
# XOR Truth Table
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

y = np.array([[0], [1], [1], [0]])

# Build the model
model = Sequential()

# Add input layer using Input(shape) and hidden layers
model.add(Input(shape=(2,))) # Input layer with shape (2,) for 2 inputs
model.add(Dense(units=4, activation='relu'))  # Hidden layer with 4 neurons
model.add(Dense(units=1, activation='sigmoid'))  # Output layer with 1 neuron (output of XOR)

# Compile the model
model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
history = model.fit(X, y, epochs=5000, verbose=0)

# Evaluate the model
loss, accuracy = model.evaluate(X, y)
print(f"Model Loss: {loss:.4f}")
print(f"Model Accuracy: {accuracy*100:.2f}%")

# Predicting the output for XOR inputs
predictions = model.predict(X)
print("\nPredictions for XOR inputs:")
for i, pred in enumerate(predictions):
    print(f"Input: {X[i]} => Prediction: {pred[0]:.4f} (Expected: {y[i][0]})")

# Plot training loss vs. epochs
plt.plot(history.history['loss'])
plt.title('Training Loss Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()

# Plot accuracy over epochs
plt.plot(history.history['accuracy'])
plt.title('Training Accuracy Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.show()