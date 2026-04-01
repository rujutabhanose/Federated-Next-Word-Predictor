"""
Federated Learning Client
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import flwr as fl
from model.lstm_model import NextWordLSTM, get_model_params, set_model_params
import json
import numpy as np

class NextWordClient(fl.client.NumPyClient):
    def __init__(self, client_id, model, tokenizer, device, seq_length=5):
        self.client_id = client_id
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.seq_length = seq_length
        
        # Load client data
        self.train_loader, self.test_loader = self.load_data()
        
    def load_data(self):
        """Load and prepare client's data"""
        # Load messages
        with open(f"data/clients/client_{self.client_id}.json", 'r') as f:
            data = json.load(f)
            messages = data['messages']
        
        # Create sequences
        X, y = self.create_sequences(messages)
        
        # Split train/test (80/20)
        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Create dataloaders
        train_dataset = TensorDataset(
            torch.tensor(X_train, dtype=torch.long),
            torch.tensor(y_train, dtype=torch.long)
        )
        test_dataset = TensorDataset(
            torch.tensor(X_test, dtype=torch.long),
            torch.tensor(y_test, dtype=torch.long)
        )
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        return train_loader, test_loader
    
    def create_sequences(self, messages):
        """Create input-output sequences from messages."""
        X, y = [], []
        pad_id = self.tokenizer.word2idx["<PAD>"]

        for message in messages:
            tokens = self.tokenizer.tokenize(message)
            indices = self.tokenizer.encode(tokens)

            for i in range(1, len(indices)):
                seq = indices[max(0, i - self.seq_length) : i]
                if len(seq) < self.seq_length:
                    seq = [pad_id] * (self.seq_length - len(seq)) + seq
                X.append(seq)
                y.append(indices[i])

        return np.array(X), np.array(y)
    
    def get_parameters(self, config):
        """Return model parameters"""
        return get_model_params(self.model)
    
    def fit(self, parameters, config):
        """Train model with local data"""
        # Set model parameters
        set_model_params(self.model, parameters)
        
        # Training configuration
        epochs = config.get("epochs", 5)
        learning_rate = config.get("learning_rate", 0.001)
        
        # Train
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        
        self.model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for inputs, targets in self.train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                optimizer.zero_grad()
                outputs, _ = self.model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(self.train_loader)
            print(f"Client {self.client_id} - Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        
        # Return updated parameters and training metrics
        return get_model_params(self.model), len(self.train_loader.dataset), {
            "client_id": self.client_id,
            "train_loss": avg_loss
        }
    
    def evaluate(self, parameters, config):
        """Evaluate model on local test data"""
        # Set model parameters
        set_model_params(self.model, parameters)
        
        self.model.eval()
        criterion = nn.CrossEntropyLoss()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in self.test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                outputs, _ = self.model(inputs)
                loss = criterion(outputs, targets)
                
                total_loss += loss.item()
                
                _, predicted = torch.max(outputs, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
        
        avg_loss = total_loss / len(self.test_loader)
        accuracy = correct / total
        
        print(f"Client {self.client_id} - Test Loss: {avg_loss:.4f}, Accuracy: {accuracy*100:.2f}%")
        
        return avg_loss, len(self.test_loader.dataset), {
            "client_id": self.client_id,
            "accuracy": accuracy
        }