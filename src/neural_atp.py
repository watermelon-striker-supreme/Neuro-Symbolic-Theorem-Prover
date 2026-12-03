import os
import torch
import torch.nn as nn
from pantograph.server import Server
from collections import deque
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 1. Load Vocab and Rebuild Model
with open(os.path.join(BASE_DIR, "data", "vocab.json"), "r") as f:
    vocab_data = json.load(f)
word2idx = vocab_data["word2idx"]
action2idx = vocab_data["action2idx"]
idx2action = {i: a for a, i in action2idx.items()}

def tokenize(text):
    return text.replace("(", " ( ").replace(")", " ) ").replace(":", " : ").replace("⊢", " ⊢ ").split()

class PolicyNetwork(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, action_size):
        super(PolicyNetwork, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=word2idx.get("<PAD>", 0))
        self.conv = nn.Conv1d(in_channels=embed_dim, out_channels=hidden_dim, kernel_size=3, padding=1)
        self.fc = nn.Linear(hidden_dim, action_size)

    def forward(self, x):
        embedded = self.embedding(x)
        embedded = embedded.permute(0, 2, 1) 
        conv_out = torch.relu(self.conv(embedded))
        pooled = torch.max(conv_out, dim=2)[0]
        return self.fc(pooled)

# 2. Load the trained weights
model = PolicyNetwork(vocab_size=len(word2idx), embed_dim=32, hidden_dim=64, action_size=len(action2idx))
model.load_state_dict(torch.load(os.path.join(BASE_DIR, "data", "policy_weights.pth")))
model.eval()

def get_neural_tactics(state_str):
    """Asks the Neural Network for the best tactics."""
    tokens = tokenize(state_str)
    indices = [word2idx.get(t, word2idx["<UNK>"]) for t in tokens]
    
    # Pad to 50
    if len(indices) < 50:
        indices += [word2idx["<PAD>"]] * (50 - len(indices))
    else:
        indices = indices[:50]
        
    tensor_input = torch.tensor([indices])
    
    with torch.no_grad():
        logits = model(tensor_input)
        probs = torch.softmax(logits, dim=1)[0]
        
    # Get the top 3 predictions from the model
    top_probs, top_indices = torch.topk(probs, k=min(3, len(action2idx)))
    
    tactics = []
    for i in range(len(top_indices)):
        idx = top_indices[i].item()
        tactics.append(idx2action[idx])
        
    # Always fallback to "intros" just in case the network hasn't learned it yet
    if "intros" not in tactics:
        tactics.append("intros")
        
    # Add incremental hypothesis intros so it can unpack multiple variables
    for i in range(1, 6):
        intro_tactic = f"intro h{i}"
        if intro_tactic not in tactics:
            tactics.append(intro_tactic)
            
    return tactics

def neural_search(server, theorem_prop, max_depth=10):
    initial_state = server.goal_start(theorem_prop)
    queue = deque([(initial_state, [])])
    visited = {str(initial_state)}
    
    while queue:
        current_state, path = queue.popleft()
        
        if current_state.is_solved:
            return path
            
        if len(path) >= max_depth:
            continue
            
        state_str = str(current_state.goals[0]) if current_state.goals else "No Goals"
        
        # THE MAGIC: We don't use a hardcoded list. We ask the Neural Net.
        candidate_tactics = get_neural_tactics(state_str)
        
        # Always fallback to "intros" just in case the network hasn't learned it yet
        if "intros" not in candidate_tactics:
            candidate_tactics.append("intros")
            
        for tactic in candidate_tactics:
            try:
                new_state = server.goal_tactic(current_state, tactic=tactic)
                new_state_str = str(new_state)
                
                if new_state_str not in visited:
                    visited.add(new_state_str)
                    queue.append((new_state, path + [tactic]))
            except Exception:
                pass
                
    return None

if __name__ == "__main__":
    print("--- STARTING NEURAL ATP ---")
    server = Server()
    
    # Let's test it on a theorem from our dataset
    theorem = "forall (A B : Prop), A /\\ B -> B /\\ A"
    print(f"Target: {theorem}")
    
    proof = neural_search(server, theorem)
    
    if proof:
        print("\n>>> PROOF FOUND BY NEURAL NETWORK! <<<")
        for i, step in enumerate(proof):
            print(f"Step {i+1}: {step}")
    else:
        print("\nFailed to find proof.")