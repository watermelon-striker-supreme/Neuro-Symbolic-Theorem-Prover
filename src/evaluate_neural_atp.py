import os
import sys
import torch
import torch.nn as nn
from pantograph.server import Server
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

                                               
from neural_atp import neural_search, word2idx, action2idx

                                                         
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

                            
HOLDOUT_THEOREMS = [
    "forall (A B : Prop), A \\/ B -> B \\/ A",
    "forall (A B C : Prop), (A -> B) -> (B -> C) -> A -> C",
    "forall (A B : Prop), A /\\ B -> A",
    "forall (A B : Prop), A -> A \\/ B",
    "forall (A B : Prop), (A -> B) -> Not B -> Not A",
    "forall (A B C : Prop), A /\\ (B \\/ C) -> (A /\\ B) \\/ (A /\\ C)"
]

def evaluate():
    print("--- EVALUATING NEURAL ATP ON HOLDOUT SET ---")
    server = Server()
    
    successes = 0
    total_time = 0
    
    for i, thm in enumerate(HOLDOUT_THEOREMS):
        print(f"\n[{i+1}/{len(HOLDOUT_THEOREMS)}] Target: {thm}")
        start_time = time.time()
        
        proof = neural_search(server, thm, max_depth=25)
        
        time_taken = time.time() - start_time
        total_time += time_taken
        
        if proof:
            print(f"  -> SUCCESS! Found in {len(proof)} steps ({time_taken:.2f}s)")
            successes += 1
        else:
            print(f"  -> FAILED after {time_taken:.2f}s")
            
    print(f"\n=== FINAL SCORE: {successes}/{len(HOLDOUT_THEOREMS)} ===")
    print(f"Average time per theorem: {total_time/len(HOLDOUT_THEOREMS):.2f}s")

if __name__ == "__main__":
    evaluate()