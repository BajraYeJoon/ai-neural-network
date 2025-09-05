import math
import random

class SimpleNeuralNetwork:
    def __init__(self):
        # Simple 2-input, 2-hidden, 1-output network
        # Weights from input to hidden layer
        self.w1 = random.uniform(-1, 1)
        self.w2 = random.uniform(-1, 1)
        self.w3 = random.uniform(-1, 1)
        self.w4 = random.uniform(-1, 1)
        
        # Weights from hidden to output layer
        self.w5 = random.uniform(-1, 1)
        self.w6 = random.uniform(-1, 1)
        
        # Biases
        self.b1 = random.uniform(-1, 1)
        self.b2 = random.uniform(-1, 1)
        self.b3 = random.uniform(-1, 1)
    
    def sigmoid(self, x):
        return 1 / (1 + math.exp(-max(-500, min(500, x))))
    
    def sigmoid_derivative(self, x):
        return x * (1 - x)
    
    def forward(self, x1, x2):
        # Hidden layer
        self.h1 = self.sigmoid(self.w1 * x1 + self.w2 * x2 + self.b1)
        self.h2 = self.sigmoid(self.w3 * x1 + self.w4 * x2 + self.b2)
        
        # Output layer
        self.output = self.sigmoid(self.w5 * self.h1 + self.w6 * self.h2 + self.b3)
        return self.output
    
    def train(self, training_data, epochs=10000, learning_rate=0.5):
        for epoch in range(epochs):
            total_error = 0
            
            for x1, x2, target in training_data:
                # Forward pass
                prediction = self.forward(x1, x2)
                
                # Calculate error
                error = target - prediction
                total_error += error ** 2
                
                # Backward pass (backpropagation)
                # Output layer gradients
                d_output = error * self.sigmoid_derivative(self.output)
                
                # Hidden layer gradients
                d_h1 = d_output * self.w5 * self.sigmoid_derivative(self.h1)
                d_h2 = d_output * self.w6 * self.sigmoid_derivative(self.h2)
                
                # Update weights and biases
                self.w5 += learning_rate * d_output * self.h1
                self.w6 += learning_rate * d_output * self.h2
                self.b3 += learning_rate * d_output
                
                self.w1 += learning_rate * d_h1 * x1
                self.w2 += learning_rate * d_h1 * x2
                self.b1 += learning_rate * d_h1
                
                self.w3 += learning_rate * d_h2 * x1
                self.w4 += learning_rate * d_h2 * x2
                self.b2 += learning_rate * d_h2
            
            if epoch % 1000 == 0:
                avg_error = total_error / len(training_data)
                print(f"Epoch {epoch}: Average Error = {avg_error:.6f}")

def main():
    print("Simple Neural Network Learning XOR Gate")
    print("=" * 40)
    
    # Create neural network
    nn = SimpleNeuralNetwork()
    
    # XOR training data: [input1, input2, expected_output]
    training_data = [
        [0, 0, 0],  # 0 XOR 0 = 0
        [0, 1, 1],  # 0 XOR 1 = 1
        [1, 0, 1],  # 1 XOR 0 = 1
        [1, 1, 0]   # 1 XOR 1 = 0
    ]
    
    print("Training data (XOR logic):")
    for x1, x2, target in training_data:
        print(f"{x1} XOR {x2} = {target}")
    
    print("\nBefore training:")
    for x1, x2, target in training_data:
        prediction = nn.forward(x1, x2)
        print(f"Input: ({x1}, {x2}) -> Prediction: {prediction:.3f}, Target: {target}")
    
    print("\nTraining...")
    nn.train(training_data, epochs=5000)
    
    print("\nAfter training:")
    for x1, x2, target in training_data:
        prediction = nn.forward(x1, x2)
        print(f"Input: ({x1}, {x2}) -> Prediction: {prediction:.3f}, Target: {target}")
    
    print("\nTesting with new inputs:")
    test_cases = [(0.1, 0.9), (0.8, 0.2), (0.9, 0.9), (0.1, 0.1)]
    for x1, x2 in test_cases:
        prediction = nn.forward(x1, x2)
        expected = 1 if (x1 > 0.5) != (x2 > 0.5) else 0
        print(f"Input: ({x1}, {x2}) -> Prediction: {prediction:.3f}, Expected: {expected}")

if __name__ == "__main__":
    main()