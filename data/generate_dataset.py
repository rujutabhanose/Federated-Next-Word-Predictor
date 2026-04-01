"""
Generate synthetic chat-like dataset for federated learning
Each client gets different conversation styles
"""
import random
import json
from pathlib import Path

# Synthetic chat messages with emojis
CHAT_TEMPLATES = {
    "casual": [
        "hey how are you doing today 😊",
        "what are you up to this weekend 🎉",
        "did you see the game last night 🏀",
        "want to grab coffee later ☕",
        "that was hilarious 😂",
        "i love this song 🎵",
        "good morning everyone 🌅",
        "have a great day 😄",
        "thanks for your help 🙏",
        "see you tomorrow 👋",
    ],
    "professional": [
        "could you please review the document 📄",
        "the meeting is scheduled for tomorrow 📅",
        "let me know if you have questions ❓",
        "i will send the report by friday 📊",
        "thank you for the update 💼",
        "please find the attachment 📎",
        "looking forward to our discussion 🤝",
        "the project is on track ✅",
        "we need to discuss the timeline ⏰",
        "great work on the presentation 👏",
    ],
    "social": [
        "can't wait for the party tonight 🎊",
        "this place looks amazing 🌟",
        "best vacation ever 🏖️",
        "so happy right now 😍",
        "missing you already 💕",
        "food looks delicious 🍕",
        "beautiful sunset today 🌇",
        "had so much fun 🎭",
        "incredible experience 🚀",
        "love hanging out with you 💯",
    ],
    "tech": [
        "the code is working perfectly 💻",
        "fixing bugs all day 🐛",
        "deployed the new feature 🚀",
        "running tests now ⚙️",
        "great collaboration today 👨‍💻",
        "learning something new every day 📚",
        "the algorithm is optimized ⚡",
        "pull request submitted ✔️",
        "debugging this issue 🔍",
        "performance improved significantly 📈",
    ]
}

def generate_client_data(client_id, num_samples=100):
    """Generate data for a specific client with certain style bias"""
    # Each client has preference for certain conversation styles
    if client_id == 0:
        styles = ["casual", "social"]
        weights = [0.7, 0.3]
    elif client_id == 1:
        styles = ["professional", "tech"]
        weights = [0.6, 0.4]
    elif client_id == 2:
        styles = ["social", "casual"]
        weights = [0.5, 0.5]
    elif client_id == 3:
        styles = ["tech", "professional"]
        weights = [0.7, 0.3]
    else:
        styles = ["casual", "professional", "social", "tech"]
        weights = [0.25, 0.25, 0.25, 0.25]
    
    messages = []
    for _ in range(num_samples):
        style = random.choices(styles, weights=weights)[0]
        message = random.choice(CHAT_TEMPLATES[style])
        messages.append(message)
    
    return messages

def save_client_datasets(num_clients=5, samples_per_client=100):
    """Generate and save datasets for all clients"""
    data_dir = Path("data/clients")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    for client_id in range(num_clients):
        messages = generate_client_data(client_id, samples_per_client)
        
        output_file = data_dir / f"client_{client_id}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump({"messages": messages}, f, ensure_ascii=False, indent=2)
        
        print(f"Generated {len(messages)} messages for client {client_id}")
    
    print(f"\nDatasets saved in {data_dir}")
    return num_clients

if __name__ == "__main__":
    num_clients = save_client_datasets(num_clients=5, samples_per_client=150)
    print(f"\n✅ Created datasets for {num_clients} clients")