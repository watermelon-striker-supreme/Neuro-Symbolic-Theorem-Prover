import json
import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

                       
with open(os.path.join(BASE_DIR, "data", "massive_training_set.json"), "r") as f:
    raw_data = json.load(f)

                     
all_states = []
all_actions = []

                                                                  
for step in raw_data:
    all_states.append(step["state"])
    all_actions.append(step["action"])

def tokenize(text):
    return text.replace("(", " ( ").replace(")", " ) ").replace(":", " : ").replace("⊢", " ⊢ ").split()

vocab = Counter()
for s in all_states:
    vocab.update(tokenize(s))
for a in all_actions:
    vocab.update(tokenize(a))

                                                 
word2idx = {word: i for i, word in enumerate(vocab.keys())}
word2idx["<PAD>"] = len(word2idx)
word2idx["<UNK>"] = len(word2idx)

                       
class ProofDataset(Dataset):
    def __init__(self, data, word2idx, max_seq_len=100):                                                      
        self.data = data
        self.word2idx = word2idx
        self.max_seq_len = max_seq_len
        
        self.action2idx = {a: i for i, a in enumerate(set(all_actions))}
        self.idx2action = {i: a for a, i in self.action2idx.items()}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        step = self.data[idx]
        
        state_tokens = tokenize(step["state"])
        state_indices = [self.word2idx.get(t, self.word2idx["<UNK>"]) for t in state_tokens]
        
        if len(state_indices) < self.max_seq_len:
            state_indices += [self.word2idx["<PAD>"]] * (self.max_seq_len - len(state_indices))
        else:
            state_indices = state_indices[:self.max_seq_len]
            
        action_idx = self.action2idx[step["action"]]
        
        return torch.tensor(state_indices), torch.tensor(action_idx)

                                       
dataset = ProofDataset(raw_data, word2idx)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)                       

print(f"Vocabulary Size: {len(word2idx)}")
print(f"Action Space Size: {len(dataset.action2idx)}")
print(f"Total Training Examples: {len(dataset)}")

                                               
with open(os.path.join(BASE_DIR, "data", "vocab.json"), "w") as f:
    json.dump({"word2idx": word2idx, "action2idx": dataset.action2idx}, f)

              
for states, actions in dataloader:
    print("\n--- SAMPLE BATCH ---")
    print("State Tensor Shape:", states.shape)
    print("Action Tensor Shape:", actions.shape)
    break