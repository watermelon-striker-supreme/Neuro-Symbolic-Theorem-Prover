import sys
import os
import json
import random
import heapq
import torch
import torch.nn as nn
import math
from pantograph.server import Server
from collections import deque
import itertools                                   

                                                
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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

                        
model = PolicyNetwork(vocab_size=len(word2idx), embed_dim=32, hidden_dim=64, action_size=len(action2idx))
model.load_state_dict(torch.load(os.path.join(BASE_DIR, "data", "policy_weights.pth")))
model.eval()

def get_neural_probs(state_str):
    """Returns a dict mapping tactic names to their predicted probabilities."""
    tokens = tokenize(state_str)
    indices = [word2idx.get(t, word2idx["<UNK>"]) for t in tokens]
    if len(indices) < 512:
        indices += [word2idx["<PAD>"]] * (512 - len(indices))
    else:
        indices = indices[:512]
        
    tensor_input = torch.tensor([indices])
    with torch.no_grad():
        logits = model(tensor_input)
        probs = torch.softmax(logits, dim=1)[0]
        
    probs_dict = {}
    for i, prob in enumerate(probs):
        if i in idx2action:
            probs_dict[idx2action[i]] = prob.item()
            
                                                               
    fallback_tactics = ["intros", "assumption", "rfl", "exfalso", "contradiction", "left", "right", "constructor"]
    for t in fallback_tactics:
        if t not in probs_dict:
            probs_dict[t] = 0.01
            
    return probs_dict

def generate_tactics(state):
    """Generates all valid structural tactics dynamically."""
    if not state.goals: return []
    goal = state.goals[0]
    target = str(goal.target)
    tactics = []
    
    def add(t):
        if t not in tactics: tactics.append(t)
            
    add("intros")
    add("assumption")
    add("exfalso")
    add("contradiction")
    
    if "=" in target: add("rfl")
    if any(op in target for op in ("∧", "/\\", "↔", "<->")):
        add("constructor")
        add("split")
    if any(op in target for op in ("∨", "\\/")):
        add("left")
        add("right")
        
    add("rename_i h1")
    add("rename_i h1 h2")
    add("rename_i h1 h2 h3")
    
    for variable in goal.variables:
        hyp_name = variable.name
        hyp_type = str(variable.t)
        if not hyp_name or hyp_type == "Prop" or "✝" in hyp_name: continue
        if "→" in hyp_type or "->" in hyp_type: add(f"apply {hyp_name}")
        add(f"exact {hyp_name}")
        if any(op in hyp_type for op in ("∧", "/\\")):
            add(f"rcases {hyp_name} with ⟨hA, hB⟩")
        if any(op in hyp_type for op in ("∨", "\\/")):
            add(f"rcases {hyp_name} with (hA | hB)")
    return tactics

def find_proof_neural(server, theorem_prop, max_depth=15):
    initial_state = server.goal_start(theorem_prop)
    
                                                                           
    tie_breaker = itertools.count()
    
                                                                                                       
    pq = [(0.0, 0, next(tie_breaker), initial_state, [], [])]
    visited = {str(initial_state)}
    
    while pq:
                                                                             
        neg_log_prob, depth, _, current_state, action_path, state_path = heapq.heappop(pq)
        
        if current_state.is_solved:
            trajectory = []
            for i in range(len(action_path)):
                trajectory.append({
                    "state": state_path[i],
                    "action": action_path[i],
                    "next_state": state_path[i+1] if i+1 < len(state_path) else "SOLVED",
                    "terminal": (i == len(action_path) - 1)
                })
            return trajectory
            
        if depth >= max_depth:
            continue
            
        state_str = str(current_state.goals[0]) if current_state.goals else "No Goals"
        
        neural_probs = get_neural_probs(state_str)
        all_tactics = generate_tactics(current_state)
        
        for tactic in all_tactics:
            try:
                new_state = server.goal_tactic(current_state, tactic=tactic)
                new_state_str = str(new_state)
                
                if new_state_str in visited:
                    continue
                visited.add(new_state_str)
                
                prob = neural_probs.get(tactic, 0.001) 
                new_neg_log_prob = neg_log_prob - math.log(prob + 1e-9)
                
                                           
                heapq.heappush(pq, (new_neg_log_prob, depth + 1, next(tie_breaker), new_state, action_path + [tactic], state_path + [state_str]))
                
            except Exception:
                pass
                
    return None

def generate_tautology(depth=2):
    if depth == 0:
        return random.choice(["A", "B", "C", "D", "E"])
    templates = [
        "P -> P", "P -> Q -> P", "(P -> Q) -> (Q -> R) -> P -> R",
        "P /\\ Q -> P", "P /\\ Q -> Q", "P -> P \\/ Q", "Q -> P \\/ Q",
        "(P \\/ Q) -> (Q \\/ P)", "P /\\ (Q \\/ R) -> (P /\\ Q) \\/ (P /\\ R)",
        "((P -> Q) /\\ (P -> R)) -> P -> (Q /\\ R)",
        "(P -> Q) -> (Not Q -> Not P)", "P \\/ (Not P)"
    ]
    template = random.choice(templates)
    p = generate_tautology(depth - 1)
    q = generate_tautology(depth - 1)
    r = generate_tautology(depth - 1)
    
    def wrap(s):
        return f"({s})" if any(op in s for op in ("->", "/\\", "\\/", "Not", " ")) else s
    
    return template.replace("P", wrap(p)).replace("Q", wrap(q)).replace("R", wrap(r))

if __name__ == "__main__":
    job_id = int(sys.argv[1])
    random.seed(job_id)
    
    server = Server()
    results = []
    
                                  
    for i in range(10):
                                                      
        inner_formula = generate_tautology(depth=random.randint(2, 3))
        theorem = f"forall (A B C D E : Prop), {inner_formula}"
        
        print(f"[{i+1}/10] Proving: {theorem[:80]}...")
        trajectory = find_proof_neural(server, theorem, max_depth=20)
        
        if trajectory:
            print(f"  -> SUCCESS! Found {len(trajectory)} steps.")
            results.append({"theorem": theorem, "trajectory": trajectory})
        else:
            print("  -> FAILED.")
            
    os.makedirs("../generated_data_neural", exist_ok=True)
    with open(f"../generated_data_neural/job_{job_id}.json", "w") as f:
        json.dump(results, f)