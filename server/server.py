"""
Federated Learning Server with FedAvg Strategy
"""
import flwr as fl
from typing import Dict, List, Tuple, Optional
import numpy as np

class FedAvgStrategy(fl.server.strategy.FedAvg):
    """Custom FedAvg Strategy with enhanced logging"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.round_losses = []
        self.round_accuracies = []
    
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[fl.common.Parameters], Dict[str, float]]:
        """Aggregate training results"""
        
        if not results:
            return None, {}
        
        # Call parent aggregate_fit
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(
            server_round, results, failures
        )
        
        # Extract and log client metrics
        client_losses = []
        for _, fit_res in results:
            if "train_loss" in fit_res.metrics:
                client_losses.append(fit_res.metrics["train_loss"])
        
        if client_losses:
            avg_loss = np.mean(client_losses)
            self.round_losses.append(avg_loss)
            print(f"\nRound {server_round} - Average Training Loss: {avg_loss:.4f}")
        
        return aggregated_parameters, aggregated_metrics
    
    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.EvaluateRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[float], Dict[str, float]]:
        """Aggregate evaluation results"""
        
        if not results:
            return None, {}
        
        # Call parent aggregate_evaluate
        aggregated_loss, aggregated_metrics = super().aggregate_evaluate(
            server_round, results, failures
        )
        
        # Extract and log client metrics
        client_accuracies = []
        for _, evaluate_res in results:
            if "accuracy" in evaluate_res.metrics:
                client_accuracies.append(evaluate_res.metrics["accuracy"])
        
        if client_accuracies:
            avg_accuracy = np.mean(client_accuracies)
            self.round_accuracies.append(avg_accuracy)
            print(f"Round {server_round} - Average Accuracy: {avg_accuracy*100:.2f}%")
        
        return aggregated_loss, aggregated_metrics

def get_strategy(initial_parameters):
    """Get federated learning strategy"""
    
    strategy = FedAvgStrategy(
        fraction_fit=1.0,  # Use all available clients for training
        fraction_evaluate=1.0,  # Use all available clients for evaluation
        min_fit_clients=2,  # Minimum number of clients for training
        min_evaluate_clients=2,  # Minimum number of clients for evaluation
        min_available_clients=2,  # Minimum number of clients that need to connect
        initial_parameters=initial_parameters,
    )
    
    return strategy