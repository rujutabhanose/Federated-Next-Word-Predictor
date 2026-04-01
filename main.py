"""
Main script to run federated learning
"""
import torch
import numpy as np
import argparse
from pathlib import Path
import json

from data.generate_dataset import save_client_datasets
from model.lstm_model import NextWordLSTM, get_model_params, set_model_params
from utils.tokenizer import SimpleTokenizer
from utils.evaluation import predict_next_word
from client.client import NextWordClient

def build_tokenizer(num_clients):
    """Build tokenizer from all client data"""
    tokenizer = SimpleTokenizer()
    all_messages = []
    
    for client_id in range(num_clients):
        with open(f"data/clients/client_{client_id}.json", 'r') as f:
            data = json.load(f)
            all_messages.extend(data['messages'])
    
    tokenizer.build_vocab(all_messages, min_freq=2)
    
    # Save tokenizer
    Path("models").mkdir(exist_ok=True)
    tokenizer.save("models/tokenizer.json")
    
    return tokenizer

def client_fn(client_id: str):
    """Create a client instance"""
    # Load tokenizer
    tokenizer = SimpleTokenizer()
    tokenizer.load("models/tokenizer.json")
    
    # Create model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NextWordLSTM(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=128,
        hidden_dim=256,
        num_layers=2,
        dropout=0.3
    ).to(device)
    
    # Create client
    client = NextWordClient(
        client_id=int(client_id),
        model=model,
        tokenizer=tokenizer,
        device=device,
        seq_length=5
    )
    
    return client

def fedavg_aggregate(results):
    """Weighted average of parameters (FedAvg)."""
    total_examples = sum(num_examples for _, num_examples in results)
    aggregated = [
        sum(params[i] * num_examples / total_examples for params, num_examples in results)
        for i in range(len(results[0][0]))
    ]
    return aggregated


def run_server(num_rounds=10, num_clients=5):
    """Run federated learning server"""
    print("🚀 Starting Federated Learning Server")
    print(f"Configuration: {num_clients} clients, {num_rounds} rounds\n")

    # Load tokenizer
    tokenizer = SimpleTokenizer()
    tokenizer.load("models/tokenizer.json")

    # Initialize global model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NextWordLSTM(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=128,
        hidden_dim=256,
        num_layers=2,
        dropout=0.3
    ).to(device)

    # Global parameters (list of numpy arrays)
    global_params = get_model_params(model)

    # Training configuration
    fit_config = {"epochs": 5, "learning_rate": 0.001}

    for round_num in range(1, num_rounds + 1):
        print(f"\n--- Round {round_num}/{num_rounds} ---")

        # Fit each client
        fit_results = []
        for cid in range(num_clients):
            c = client_fn(str(cid))
            updated_params, num_examples, metrics = c.fit(global_params, fit_config)
            fit_results.append((updated_params, num_examples))

        # FedAvg aggregation
        global_params = fedavg_aggregate(fit_results)

        # Evaluate each client
        eval_losses, eval_accs = [], []
        for cid in range(num_clients):
            c = client_fn(str(cid))
            loss, num_examples, metrics = c.evaluate(global_params, {})
            eval_losses.append(loss)
            eval_accs.append(metrics.get("accuracy", 0))

        print(f"Round {round_num} - Avg Eval Loss: {np.mean(eval_losses):.4f}, "
              f"Avg Accuracy: {np.mean(eval_accs)*100:.2f}%")

    print("\n✅ Federated Learning Complete!")

    # Load aggregated params into model
    set_model_params(model, global_params)

    # Save final model
    print("\n💾 Saving final model...")
    torch.save(model.state_dict(), "models/federated_model.pth")
    print("Model saved to models/federated_model.pth")

    return model, tokenizer

def test_predictions(model, tokenizer, device):
    """Test the trained model with sample predictions"""
    print("\n🔮 Testing Next-Word Predictions\n")
    
    test_inputs = [
        "hey how are you",
        "what are you up to",
        "the meeting is scheduled",
        "the code is working",
        "have a great"
    ]
    
    for input_text in test_inputs:
        predictions = predict_next_word(model, tokenizer, input_text, device, top_k=5)
        print(f"Input: '{input_text}'")
        print("Top 5 predictions:")
        for i, (word, prob) in enumerate(predictions, 1):
            print(f"  {i}. {word:<15} (probability: {prob:.4f})")
        print()

def main():
    parser = argparse.ArgumentParser(description="Federated Learning - Next Word Prediction")
    parser.add_argument("--clients", type=int, default=5, help="Number of clients")
    parser.add_argument("--rounds", type=int, default=10, help="Number of FL rounds")
    parser.add_argument("--samples", type=int, default=150, help="Samples per client")
    args = parser.parse_args()
    
    # Step 1: Generate datasets
    print("📊 Generating synthetic datasets...")
    save_client_datasets(num_clients=args.clients, samples_per_client=args.samples)
    
    # Step 2: Build tokenizer
    print("\n📝 Building tokenizer...")
    tokenizer = build_tokenizer(args.clients)
    
    # Step 3: Run federated learning
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n💻 Using device: {device}")
    
    model, tokenizer = run_server(num_rounds=args.rounds, num_clients=args.clients)
    
    # Step 4: Test predictions
    test_predictions(model, tokenizer, device)
    
    print("\n🎉 All done! Check 'models/' directory for saved artifacts.")

if __name__ == "__main__":
    main()