import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import os

                                                    
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

                                       
with open(os.path.join(BASE_DIR, "data", "massive_training_set.json"), "r") as f:
    raw_data = json.load(f)
with open(os.path.join(BASE_DIR, "data", "vocab.json"), "r") as f:
    vocab_data = json.load(f)

word2idx = vocab_data["word2idx"]
action2idx = vocab_data["action2idx"]
idx2action = {i: a for a, i in action2idx.items()}

def tokenize(text):
    return text.replace("(", " ( ").replace(")", " ) ").replace(":", " : ").replace("⊢", " ⊢ ").split()

class ProofDataset(Dataset):
    def __init__(self, data, word2idx, action2idx, max_seq_len=50):
        self.data = data
        self.word2idx = word2idx
        self.action2idx = action2idx
        self.max_seq_len = max_seq_len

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

                                                                    
dataset = ProofDataset(raw_data, word2idx, action2idx)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

                              
class PolicyNetwork(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, action_size):
        super(PolicyNetwork, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=word2idx["<PAD>"])
        
                                                                                    
                                                                               
        self.conv = nn.Conv1d(in_channels=embed_dim, out_channels=hidden_dim, kernel_size=3, padding=1)
        
        self.fc = nn.Linear(hidden_dim, action_size)

    def forward(self, x):
                                        
        embedded = self.embedding(x)                                   
        
                                                        
        embedded = embedded.permute(0, 2, 1) 
        
        conv_out = torch.relu(self.conv(embedded))
        
                                                               
        pooled = torch.max(conv_out, dim=2)[0]                           
        
        logits = self.fc(pooled)                            
        return logits

                  
def train():
    vocab_size = len(word2idx)
    action_size = len(action2idx)
    
    model = PolicyNetwork(vocab_size=vocab_size, embed_dim=32, hidden_dim=64, action_size=action_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    
    print("--- STARTING TRAINING ---")
    epochs = 200
    for epoch in range(epochs):
        total_loss = 0
        for states, actions in dataloader:
            optimizer.zero_grad()
            outputs = model(states)
            loss = criterion(outputs, actions)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(dataloader):.4f}")
            
    print("\n--- TRAINING COMPLETE ---")
    
                                       
    test_state = dataset[0][0].unsqueeze(0)                      
    with torch.no_grad():
        prediction = model(test_state)
        predicted_action_idx = torch.argmax(prediction, dim=1).item()
        
    print(f"Test State:\n{raw_data[0]['state']}")
    print(f"\nExpected Action: {raw_data[0]['action']}")
    print(f"Predicted Action: {idx2action[predicted_action_idx]}")

    torch.save(model.state_dict(), os.path.join(BASE_DIR, "data", "policy_weights.pth"))
    print("Model weights saved to data/policy_weights.pth")

if __name__ == "__main__":
    train()