"""
Evaluation utilities for next-word prediction
"""
import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

def evaluate_model(model, test_loader, device):
    """Evaluate model on test data"""
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs, _ = model(inputs)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            
            # Calculate accuracy
            _, predicted = torch.max(outputs, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
    
    avg_loss = total_loss / len(test_loader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy

def calculate_top_k_accuracy(model, test_loader, device, k=3):
    """Calculate top-k accuracy"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs, _ = model(inputs)
            
            # Get top k predictions
            _, top_k_pred = torch.topk(outputs, k, dim=1)
            
            # Check if target is in top k
            for i in range(targets.size(0)):
                if targets[i] in top_k_pred[i]:
                    correct += 1
                total += 1
    
    top_k_acc = 100 * correct / total
    return top_k_acc

def predict_next_word(model, tokenizer, input_text, device, top_k=5, seq_length=5):
    """Predict next word given input text."""
    model.eval()
    
    # Tokenize input
    tokens = tokenizer.tokenize(input_text)
    indices = tokenizer.encode(tokens)

    if len(indices) < seq_length:
        pad_id = tokenizer.word2idx.get("<PAD>", 0)
        indices = [pad_id] * (seq_length - len(indices)) + indices
    elif len(indices) > seq_length:
        indices = indices[-seq_length:]

    # Convert to tensor
    input_tensor = torch.tensor([indices]).to(device)

    with torch.no_grad():
        output, _ = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)

        # Get top k predictions
        top_probs, top_indices = torch.topk(probabilities[0], top_k)

        predictions = []
        for prob, idx in zip(top_probs, top_indices):
            word = tokenizer.idx2word.get(idx.item(), "<UNK>")
            predictions.append((word, prob.item()))
    
    return predictions