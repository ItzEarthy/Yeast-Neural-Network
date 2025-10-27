import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
import numpy as np

# --- 1. Load and Preprocess the Yeast Dataset ---

def load_data(train_path, test_path):
    """Loads and preprocesses the yeast dataset from text files."""
    # Load data using pandas, as it's a simple CSV format with no header
    train_df = pd.read_csv(train_path, header=None)
    test_df = pd.read_csv(test_path, header=None)

    # Separate features (X) and labels (y)
    # Features are the first 8 columns (0-7)
    X_train_raw = train_df.iloc[:, :-1].values
    y_train_raw = train_df.iloc[:, -1].values
    
    X_test_raw = test_df.iloc[:, :-1].values
    y_test_raw = test_df.iloc[:, -1].values

    # It's crucial to scale features for neural networks for better performance.
    # StandardScaler standardizes features by removing the mean and scaling to unit variance.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    
    # Neural networks require class labels to be zero-indexed (e.g., 0, 1, 2...).
    # To avoid unseen label issues between train/test splits, fit the LabelEncoder
    # on the combined set of labels and then transform both.
    le = LabelEncoder()
    all_labels = np.concatenate([y_train_raw, y_test_raw])
    le.fit(all_labels)
    y_train = le.transform(y_train_raw)
    y_test = le.transform(y_test_raw)

    # Convert numpy arrays to PyTorch tensors, which are the fundamental data structure for PyTorch.
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long) # Labels should be of type long
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)
    
    # Find the number of unique classes for the output layer of the network
    num_classes = len(le.classes_)
    
    return X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor, num_classes

# --- 2. Define the Neural Network Architecture ---
# This class defines the structure of our network as requested:
# an input layer, two hidden layers, and an output layer.
class ThreeLayerNet(nn.Module):
    def __init__(self, input_size, hidden1_size, hidden2_size, num_classes):
        super(ThreeLayerNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden1_size),
            nn.ReLU(),  # A common activation function that helps the network learn non-linear patterns.
            nn.Linear(hidden1_size, hidden2_size),
            nn.ReLU(),
            nn.Linear(hidden2_size, num_classes) # The output layer has one node per class.
        )

    def forward(self, x):
        return self.network(x)

# --- 3. Training and Evaluation Function ---
def train_and_evaluate(model, train_loader, test_tensor, test_labels, learning_rate, num_epochs=50):
    """Helper function to train and evaluate a model, returning the final test accuracy."""
    criterion = nn.CrossEntropyLoss() # This is the standard loss function for multi-class classification tasks.
    optimizer = optim.Adam(model.parameters(), lr=learning_rate) # Adam is an efficient and popular optimization algorithm.
    
    # Training loop
    model.train() # Set the model to training mode
    for epoch in range(num_epochs):
        for data, targets in train_loader:
            optimizer.zero_grad() # Reset gradients from the previous step
            outputs = model(data) # 1. Forward pass: compute predicted outputs by passing inputs to the model
            loss = criterion(outputs, targets) # 2. Calculate the loss
            loss.backward() # 3. Backward pass: compute gradient of the loss with respect to model parameters
            optimizer.step() # 4. Update weights: call step() to update the model's weights

    # Evaluation loop
    model.eval() # Set the model to evaluation mode (disables things like dropout)
    with torch.no_grad(): # Disables gradient calculation to save memory and computations
        test_outputs = model(test_tensor)
        _, predicted = torch.max(test_outputs.data, 1) # Get the index of the max log-probability
        total = test_labels.size(0)
        correct = (predicted == test_labels).sum().item()
        accuracy = 100 * correct / total
    return accuracy

# --- Main Execution Block ---
if __name__ == "__main__":
    # Define file paths (absolute paths on this machine)
    TRAIN_FILE = r'yeast_train.txt'
    TEST_FILE = r'yeast_test.txt'
    
    # Load and prepare the data
    X_train, y_train, X_test, y_test, NUM_CLASSES = load_data(TRAIN_FILE, TEST_FILE)

    # A DataLoader is used to feed the training data to the network in manageable batches.
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    # ====================================================================
    # Part 2: Hyperparameter Tuning Experiments
    # ====================================================================

    # --- Experiment 1: Try at least 3 values of learning rates ---
    print("--- Starting Experiment 1: Learning Rate Tuning ---")
    learning_rates = [0.1, 0.01, 0.001]
    lr_accuracies = []
    
    for lr in learning_rates:
        print(f"Training with learning rate: {lr}...")
        # We must create a new model instance for each experiment run
        model = ThreeLayerNet(input_size=X_train.shape[1], hidden1_size=64, hidden2_size=32, num_classes=NUM_CLASSES)
        acc = train_and_evaluate(model, train_loader, X_test, y_test, learning_rate=lr)
        lr_accuracies.append(acc)
        print(f"  > Test Accuracy: {acc:.2f}%")

    # --- Experiment 2: Try at least 3 values for nodes in the 1st hidden layer ---
    print("\n--- Starting Experiment 2: 1st Hidden Layer Nodes Tuning ---")
    hidden1_nodes = [16, 64, 128]
    h1_accuracies = []

    for nodes in hidden1_nodes:
        print(f"Training with {nodes} nodes in the 1st hidden layer...")
        # For this experiment, we fix the 2nd hidden layer and use a good learning rate from Experiment 1 (e.g., 0.01)
        model = ThreeLayerNet(input_size=X_train.shape[1], hidden1_size=nodes, hidden2_size=32, num_classes=NUM_CLASSES)
        acc = train_and_evaluate(model, train_loader, X_test, y_test, learning_rate=0.01)
        h1_accuracies.append(acc)
        print(f"  > Test Accuracy: {acc:.2f}%")
        
    # --- Experiment 3: Try at least 3 values for nodes in the 2nd hidden layer ---
    print("\n--- Starting Experiment 3: 2nd Hidden Layer Nodes Tuning ---")
    hidden2_nodes = [16, 32, 64]
    h2_accuracies = []
    
    for nodes in hidden2_nodes:
        print(f"Training with {nodes} nodes in the 2nd hidden layer...")
        # Here, we fix the 1st hidden layer and use the same good learning rate
        model = ThreeLayerNet(input_size=X_train.shape[1], hidden1_size=64, hidden2_size=nodes, num_classes=NUM_CLASSES)
        acc = train_and_evaluate(model, train_loader, X_test, y_test, learning_rate=0.01)
        h2_accuracies.append(acc)
        print(f"  > Test Accuracy: {acc:.2f}%")
        
    # ====================================================================
    # Plotting all results
    # ====================================================================
    print("\n--- Generating Plots ---")
    
    # Plot for learning rate experiment
    plt.figure(figsize=(10, 6))
    plt.plot(learning_rates, lr_accuracies, marker='o', linestyle='-')
    plt.xscale('log') # A log scale is standard for visualizing learning rates
    plt.title('Test Accuracy vs. Learning Rate')
    plt.xlabel('Learning Rate')
    plt.ylabel('Test Accuracy (%)')
    plt.grid(True)
    plt.show()
    
    # Plot for 1st hidden layer experiment
    plt.figure(figsize=(10, 6))
    plt.plot(hidden1_nodes, h1_accuracies, marker='o', linestyle='-')
    plt.title('Test Accuracy vs. Nodes in 1st Hidden Layer')
    plt.xlabel('Number of Nodes (1st Hidden Layer)')
    plt.ylabel('Test Accuracy (%)')
    plt.grid(True)
    plt.show()
        
    # Plot for 2nd hidden layer experiment
    # Note: The assignment has a typo on the x-axis label. It should be number of nodes, not learning rates.
    plt.figure(figsize=(10, 6))
    plt.plot(hidden2_nodes, h2_accuracies, marker='o', linestyle='-')
    plt.title('Test Accuracy vs. Nodes in 2nd Hidden Layer')
    plt.xlabel('Number of Nodes (2nd Hidden Layer)')
    plt.ylabel('Test Accuracy (%)')
    plt.grid(True)
    plt.show()