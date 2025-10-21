import numpy as np

def step_function(x):
    return 1 if x >= 0 else 0

def perceptron_train(X, y, lr=0.1, epochs=100):
    w = np.random.uniform(-1, 1)
    b = np.random.uniform(-1, 1)

    for _ in range(epochs):
        total_error = 0
        for i in range(len(X)):
            net = X[i] * w + b
            y_pred = step_function(net)
            error = y[i] - y_pred
            w += lr * error * X[i]
            b += lr * error
            total_error += abs(error)
        if total_error == 0:
            break
    return w, b

def perceptron_predict(x, w, b):
    net = x * w + b
    return step_function(net)

# ASCII values for digits 0 through 9
X = np.array([ord(str(i)) for i in range(10)])

# Normalize inputs between 0 and 1
X_norm = (X - X.min()) / (X.max() - X.min())

# Labels: 0 for Even, 1 for Odd
y = np.array([0 if i % 2 == 0 else 1 for i in range(10)])

# Train perceptron
w, b = perceptron_train(X_norm, y, lr=0.1, epochs=100)

print("ASCII | Digit | Prediction (0=Even,1=Odd)")
for i in range(10):
    # Normalize before prediction
    x_norm = (ord(str(i)) - X.min()) / (X.max() - X.min())
    pred = perceptron_predict(x_norm, w, b)
    print(f"{ord(str(i)):>5} | {i:>5} | {pred:>18}")
