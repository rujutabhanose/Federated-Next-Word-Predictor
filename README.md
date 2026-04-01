# Federated Next-Word Predictor

This repository implements a prototype federated learning pipeline for next-word prediction using a shared LSTM model.
The design keeps each cliens raw text local while aggregating client-side model updates on a central server.t

## Technical Summary

- Data: synthetic per-client chat utterances and optional DailyDialog-based client splits.
- Model: shared LSTM next-word predictor with an embedding layer, 2-layer LSTM, dropout, and linear output.
- Federated algorithm: Federated Averaging (FedAvg) over model parameters.
- Execution modes: process-local FL loop in `main.py`, Streamlit UI in `app.py`, and Flower-compatible client/server modules.

## Core Components

### `data/generate_dataset.py`
- Generates synthetic chat messages for each client.
- Assigns distinct style biases per client to simulate non-IID data.
- Writes `data/clients/client_{id}.json` with `messages` arrays.

### `data/load_daily_dialog.py`
- Loads `data/daily-dialog-dataset/train.csv` and `validation.csv`.
- Parses dialogs and groups utterances by emotion.
- Creates per-client non-IID datasets by sampling weighted emotion groups.

### `utils/tokenizer.py`
- Builds a shared vocabulary from all client messages.
- Uses special tokens: `<PAD>`, `<UNK>`, `<SOS>`, `<EOS>`.
- Preserves emojis as separate tokens.
- Normalizes punctuation and lowercases text.
- Saves `models/tokenizer.json` for inference.

### `model/lstm_model.py`
- Defines `NextWordLSTM` with:
  - `nn.Embedding(vocab_size, 128)`
  - `nn.LSTM(128, 256, num_layers=2, dropout=0.3, batch_first=True)`
  - `nn.Dropout(0.3)`
  - `nn.Linear(256, vocab_size)`
- The model returns logits for the next token based on the final LSTM step.
- Includes `get_model_params()` and `set_model_params()` for parameter exchange.

### `client/client.py`
- Implements `NextWordClient(fl.client.NumPyClient)`.
- Loads local client data from `data/clients/client_{id}.json`.
- Creates fixed-length training sequences with left padding to `seq_length=5`.
- `fit(parameters, config)` trains locally with Adam and cross-entropy loss.
- `evaluate(parameters, config)` computes local loss and token accuracy.
- Returns updated parameters and client metrics for aggregation.

### `server/server.py`
- Extends `fl.server.strategy.FedAvg` with `FedAvgStrategy`.
- Logs average training loss and evaluation accuracy across clients.
- Configures client fractions and minimum client counts.
- Supports Flower-based distributed training.

### `main.py`
- Orchestrates process-local federated training.
- Builds the shared tokenizer from all client data.
- Initializes a global model and uses `NextWordClient` instances for local updates.
- Aggregates updates via weighted FedAvg:
  - each cliens parameters are weighted by its training example count.t
- Evaluates the aggregated global model on each cliens local test set.t
- Saves the final global model to `models/federated_model.pth`.

### `app.py`
- Provides a Streamlit UI with `Training` and `Prediction` tabs.
- Training tab allows selecting dataset, client count, rounds, epochs, and sample size.
- Predictions use the saved tokenizer and global model.
- Includes CSS styling for a polished interface.

## Federated Learning Details

### Clients
- Each client holds a private dataset in `data/clients/client_{id}.json`.
- The client dataset is either synthetic or derived from DailyDialog.
- Clients do not share raw text with the server.
- Local computation occurs entirely within `client/client.py`.

### Server
- The server maintains the global model parameters.
- It distributes current parameters to clients each round.
- It aggregates returned client updates with FedAvg.
- In `main.py`, aggregation is done directly in-process.
- In `server/server.py`, aggregation is done via Flower strategy logic.

### FedAvg algorithm
- Client training updates are aggregated as follows:
  - `θ_global = Σ_k (n_k / N) θ_k`
- `n_k`: local training example count for client `k`
- `N` = total examples across participating clients
- This weights larger clients proportionally more in the global update.

## Inference

Prediction workflow:

1. Load `models/tokenizer.json`.
2. Instantiate `NextWordLSTM(vocab_size=tokenizer.vocab_size)`.
3. Load `models/federated_model.pth`.
4. Tokenize input text and left-pad/truncate to length 5.
5. Run the model, apply softmax, and return top-K next tokens.

## Run Instructions

### Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run process-local federated training

```bash
python main.py --clients 5 --rounds 10 --samples 150
```

### Run the Streamlit UI

```bash
streamlit run app.py
```

## Notes

- The current FL pipeline is implemented as a simulated local federation, not a fully remote deployment.
- The repo supports Flower-compatible client/server code for future distributed execution.
- The model uses a fixed sequence length of 5 and parameter aggregation rather than gradient aggregation.

## File structure

- `app.py` — Streamlit UI and federated training generator
- `main.py` — explicit pipeline for federated training
- `client/` — Federated client implementation
- `server/` — Flower FedAvg strategy
- `data/` — dataset generation and loader utilities
- `model/` — LSTM model and parameter serialization
- `utils/` — tokenizer and evaluation helpers
- `models/` — saved model and tokenizer artifacts