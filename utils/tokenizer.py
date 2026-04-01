"""
Simple tokenizer for chat messages and emojis
"""
import re
import json
from pathlib import Path
from collections import Counter

class SimpleTokenizer:
    def __init__(self):
        self.word2idx = {"<PAD>": 0, "<UNK>": 1, "<SOS>": 2, "<EOS>": 3}
        self.idx2word = {0: "<PAD>", 1: "<UNK>", 2: "<SOS>", 3: "<EOS>"}
        self.vocab_size = 4
        
    def build_vocab(self, messages, min_freq=2):
        """Build vocabulary from messages"""
        word_counts = Counter()
        
        for message in messages:
            tokens = self.tokenize(message)
            word_counts.update(tokens)
        
        # Add words that appear at least min_freq times
        for word, count in word_counts.items():
            if count >= min_freq and word not in self.word2idx:
                self.word2idx[word] = self.vocab_size
                self.idx2word[self.vocab_size] = word
                self.vocab_size += 1
        
        print(f"Vocabulary size: {self.vocab_size}")
        return self.vocab_size
    
    def tokenize(self, text):
        """Tokenize text into words and emojis."""
        # Extract emojis
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"
            "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF"
            "\U0001F1E0-\U0001F1FF"
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+",
            flags=re.UNICODE
        )

        emojis = emoji_pattern.findall(text)
        text_no_emoji = emoji_pattern.sub(' EMOJI ', text)

        # Normalize and clean punctuation
        text_no_emoji = text_no_emoji.lower()
        text_no_emoji = re.sub(r"[^a-z0-9'\s]", ' ', text_no_emoji)
        text_no_emoji = re.sub(r"\s+", ' ', text_no_emoji).strip()

        words = text_no_emoji.split()

        tokens = []
        emoji_idx = 0
        for word in words:
            if word == 'emoji' and emoji_idx < len(emojis):
                tokens.append(emojis[emoji_idx])
                emoji_idx += 1
            else:
                tokens.append(word)

        return tokens
    
    def encode(self, tokens):
        """Convert tokens to indices"""
        return [self.word2idx.get(token, self.word2idx["<UNK>"]) for token in tokens]
    
    def decode(self, indices):
        """Convert indices to tokens"""
        return [self.idx2word.get(idx, "<UNK>") for idx in indices]
    
    def save(self, path):
        """Save tokenizer"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'word2idx': self.word2idx,
                'idx2word': {int(k): v for k, v in self.idx2word.items()},
                'vocab_size': self.vocab_size
            }, f, ensure_ascii=False)
    
    def load(self, path):
        """Load tokenizer"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.word2idx = data['word2idx']
            self.idx2word = {int(k): v for k, v in data['idx2word'].items()}
            self.vocab_size = data['vocab_size']