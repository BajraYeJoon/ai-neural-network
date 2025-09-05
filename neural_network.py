import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        # Initialize weights randomly
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_derivative(self, x):
        return x * (1 - x)
    
    def forward(self, X):
        # Forward propagation
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)
        return self.a2
    
    def backward(self, X, y, output):
        # Backward propagation
        m = X.shape[0]
        
        # Calculate gradients
        dZ2 = output - y
        dW2 = np.dot(self.a1.T, dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m
        
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self.sigmoid_derivative(self.a1)
        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m
        
        return dW1, db1, dW2, db2
    
    def train(self, X, y, epochs=1000, learning_rate=0.1):
        costs = []
        
        for i in range(epochs):
            # Forward propagation
            output = self.forward(X)
            
            # Calculate cost
            cost = np.mean((output - y) ** 2)
            costs.append(cost)
            
            # Backward propagation
            dW1, db1, dW2, db2 = self.backward(X, y, output)
            
            # Update weights
            self.W1 -= learning_rate * dW1
            self.b1 -= learning_rate * db1
            self.W2 -= learning_rate * dW2
            self.b2 -= learning_rate * db2
            
            if i % 100 == 0:
                print(f"Epoch {i}, Cost: {cost:.4f}")
        
        return costs
    
    def predict(self, X):
        output = self.forward(X)
        return np.argmax(output, axis=1)

def prepare_data():
    # Load digit dataset
    digits = load_digits()
    X = digits.data / 16.0  # Normalize pixel values
    y = digits.target
    
    # Convert labels to one-hot encoding
    y_onehot = np.zeros((len(y), 10))
    y_onehot[np.arange(len(y)), y] = 1
    
    return train_test_split(X, y_onehot, y, test_size=0.2, random_state=42)

def main():
    print("Building Neural Network for Digit Recognition...")
    
    # Prepare data
    X_train, X_test, y_train_onehot, y_test_onehot, y_train, y_test = prepare_data()
    
    # Create neural network
    nn = NeuralNetwork(input_size=64, hidden_size=32, output_size=10)
    
    # Train the network
    print("\nTraining the neural network...")
    costs = nn.train(X_train, y_train_onehot, epochs=500, learning_rate=0.5)
    
    # Make predictions
    train_predictions = nn.predict(X_train)
    test_predictions = nn.predict(X_test)
    
    # Calculate accuracy
    train_accuracy = np.mean(train_predictions == y_train) * 100
    test_accuracy = np.mean(test_predictions == y_test) * 100
    
    print(f"\nTraining Accuracy: {train_accuracy:.2f}%")
    print(f"Test Accuracy: {test_accuracy:.2f}%")
    
    # Plot training cost
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(costs)
    plt.title('Training Cost Over Time')
    plt.xlabel('Epochs')
    plt.ylabel('Cost')
    
    # Show some predictions
    plt.subplot(1, 2, 2)
    digits = load_digits()
    for i in range(6):
        plt.subplot(2, 3, i + 1)
        plt.imshow(digits.images[i], cmap='gray')
        prediction = nn.predict(X_test[i:i+1])[0]
        actual = y_test[i]
        plt.title(f'Pred: {prediction}, Actual: {actual}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()