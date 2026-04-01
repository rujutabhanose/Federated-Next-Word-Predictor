"""
Load and distribute the DailyDialog dataset across federated clients.

Dialogs are classified by dominant emotion and assigned to clients with
non-IID weights (mirrors the style-bias of the synthetic dataset):
  Client 0 — 70% neutral  + 30% positive
  Client 1 — 60% positive + 40% neutral
  Client 2 — 50% negative + 50% neutral
  Client 3 — 60% surprise + 40% neutral
  Client 4 — 25% each group (balanced)

Emotion codes (DailyDialog):
  0=neutral  1=anger  2=disgust  3=fear  4=happiness  5=sadness  6=surprise
"""
import csv
import json
import random
import re
from pathlib import Path

DATASET_PATH = "data/daily-dialog-dataset"

# Emotion → group mapping
def _emotion_group(emotions: list[int]) -> str:
    """Return the dominant non-neutral group of a dialog, or 'neutral'."""
    counts = {0: 0, "positive": 0, "negative": 0, "surprise": 0}
    for e in emotions:
        if e == 0:
            counts[0] += 1
        elif e == 4:
            counts["positive"] += 1
        elif e == 6:
            counts["surprise"] += 1
        elif e in (1, 2, 3, 5):
            counts["negative"] += 1
    # Pick the most frequent non-neutral group; fall back to neutral
    best = max(("positive", "negative", "surprise"), key=lambda k: counts[k])
    if counts[best] > 0:
        return best
    return "neutral"


def _extract_turns(dialog_str: str) -> list[str]:
    """
    Extract individual utterance strings from the raw dialog field.
    The field stores adjacent Python string literals which ast.literal_eval
    concatenates; we parse them directly with regex instead.
    """
    matches = re.findall(r"'([^']*)'|\"([^\"]*)\"", dialog_str)
    turns = []
    for sq, dq in matches:
        text = (sq or dq).strip()
        if len(text) > 3:   # filter out stray empty / punctuation tokens
            turns.append(text)
    return turns


def _parse_emotions(emotion_str: str) -> list[int]:
    """Parse '[0 4 0 2]' style string into a list of ints."""
    try:
        return list(map(int, emotion_str.strip()[1:-1].split()))
    except Exception:
        return [0]


def _load_csv(filepath: str) -> list[tuple[list[str], list[int]]]:
    """Return list of (turns, emotions) for every row in a CSV file."""
    results = []
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            turns = _extract_turns(row["dialog"])
            emotions = _parse_emotions(row.get("emotion", "[0]"))
            if turns:
                results.append((turns, emotions))
    return results


# Per-client group weights  (neutral, positive, negative, surprise)
_CLIENT_WEIGHTS = {
    0: {"neutral": 0.70, "positive": 0.30, "negative": 0.00, "surprise": 0.00},
    1: {"neutral": 0.40, "positive": 0.60, "negative": 0.00, "surprise": 0.00},
    2: {"neutral": 0.50, "positive": 0.00, "negative": 0.50, "surprise": 0.00},
    3: {"neutral": 0.40, "positive": 0.00, "negative": 0.00, "surprise": 0.60},
    4: {"neutral": 0.25, "positive": 0.25, "negative": 0.25, "surprise": 0.25},
}


def save_daily_dialog_datasets(
    num_clients: int = 5,
    samples_per_client: int = 2000,
    dataset_path: str = DATASET_PATH,
    seed: int = 42,
) -> int:
    """
    Load DailyDialog train + validation splits, group dialogs by emotion,
    then sample utterances for each client according to non-IID weights.
    Saves JSON files to data/clients/client_X.json.
    """
    random.seed(seed)

    print("Loading DailyDialog …")
    all_dialogs: list[tuple[list[str], list[int]]] = []
    for split in ("train.csv", "validation.csv"):
        path = Path(dataset_path) / split
        if path.exists():
            rows = _load_csv(str(path))
            all_dialogs.extend(rows)
            print(f"  {split}: {len(rows)} dialogs")

    if not all_dialogs:
        raise FileNotFoundError(
            f"No CSV files found in {dataset_path}. "
            "Expected train.csv and/or validation.csv."
        )

    # Bucket dialogs by emotion group
    buckets: dict[str, list[str]] = {
        "neutral": [], "positive": [], "negative": [], "surprise": []
    }
    for turns, emotions in all_dialogs:
        group = _emotion_group(emotions)
        buckets[group].extend(turns)

    print(f"  Utterances by group — " +
          ", ".join(f"{k}: {len(v)}" for k, v in buckets.items()))

    data_dir = Path("data/clients")
    data_dir.mkdir(parents=True, exist_ok=True)

    for client_id in range(num_clients):
        weights = _CLIENT_WEIGHTS.get(client_id, _CLIENT_WEIGHTS[4])
        messages: list[str] = []

        for group, ratio in weights.items():
            n = int(samples_per_client * ratio)
            pool = buckets[group]
            if not pool:
                continue
            # Sample with replacement if pool is smaller than required
            sampled = random.choices(pool, k=n) if n > len(pool) else random.sample(pool, n)
            messages.extend(sampled)

        random.shuffle(messages)

        out = data_dir / f"client_{client_id}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"messages": messages}, f, ensure_ascii=False, indent=2)

        print(f"  Client {client_id}: {len(messages)} utterances saved")

    print(f"\nDailyDialog client datasets saved to {data_dir}/")
    return num_clients


if __name__ == "__main__":
    save_daily_dialog_datasets()
