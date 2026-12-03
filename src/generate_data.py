from pantograph.server import Server
from collections import deque, Counter
import time
import json
import os

def generate_tactics(state):
    if not state.goals:
        return []
    
    goal = state.goals[0]
    target = str(goal.target)
    tactics = []
    
    def add(t):
        if t not in tactics:
            tactics.append(t)
            
    # 1. Structural tactics
    add("intros")
    for i in range(1, 6):
        add(f"intro h{i}")
    add("assumption")
    
    # 2. Target-dependent tactics
    if "=" in target:
        add("rfl")
    if any(op in target for op in ("∧", "/\\", "↔", "<->")):
        add("constructor")
        add("split")
    if any(op in target for op in ("∨", "\\/")):
        add("left")
        add("right")
        
    # 3. Rename inaccessible names (the dagger ✝ problem)
    add("rename_i h1")
    add("rename_i h1 h2")
    add("rename_i h1 h2 h3")
    add("rename_i h1 h2 h3 h4")
    add("rename_i h1 h2 h3 h4 h5")
    
    # 4. Hypothesis-dependent tactics
    for variable in goal.variables:
        hyp_name = variable.name
        hyp_type = str(variable.t)
        
        # Skip inaccessible names and Prop types
        if not hyp_name or hyp_type == "Prop" or "✝" in hyp_name:
            continue
            
        if "→" in hyp_type or "->" in hyp_type:
            add(f"apply {hyp_name}")
        add(f"exact {hyp_name}")
        
        # Conjunctions and Disjunctions (using rcases is cleaner than cases)
        if any(op in hyp_type for op in ("∧", "/\\")):
            add(f"rcases {hyp_name} with ⟨hA, hB⟩")
            add(f"cases {hyp_name}")
        if any(op in hyp_type for op in ("∨", "\\/")):
            add(f"rcases {hyp_name} with (hA | hB)")
            add(f"cases {hyp_name}")
            
    return tactics

def find_proof(server, theorem_prop, max_depth=12):
    initial_state = server.goal_start(theorem_prop)
    queue = deque([(initial_state, [], [])])
    visited = {str(initial_state)}
    
    stats = {
        "expanded": 0, "attempted": 0, "duplicates": 0, 
        "depth_pruned": 0, "max_depth_seen": 0, "failures": Counter()
    }
    
    while queue:
        current_state, action_path, state_path = queue.popleft()
        stats["expanded"] += 1
        current_depth = len(action_path)
        stats["max_depth_seen"] = max(stats["max_depth_seen"], current_depth)
        
        if current_state.is_solved:
            trajectory = []
            for i in range(len(action_path)):
                trajectory.append({
                    "state": state_path[i],
                    "action": action_path[i],
                    "next_state": state_path[i+1] if i+1 < len(state_path) else "SOLVED",
                    "terminal": (i == len(action_path) - 1)
                })
            return trajectory, stats
            
        if current_depth >= max_depth:
            stats["depth_pruned"] += 1
            continue
            
        candidate_tactics = generate_tactics(current_state)
        
        for tactic in candidate_tactics:
            stats["attempted"] += 1
            try:
                new_state = server.goal_tactic(current_state, tactic=tactic)
                new_state_str = str(new_state)
                
                if new_state_str in visited:
                    stats["duplicates"] += 1
                    continue
                    
                visited.add(new_state_str)
                queue.append((new_state, action_path + [tactic], state_path + [str(current_state)]))
                
            except Exception as e:
                err_msg = str(e).split('\n')[0]
                stats["failures"][err_msg] += 1
                
    return None, stats

def main():
    print("--- STARTING DATA GENERATION ---")
    server = Server()
    
    theorems = [
        "forall (A B : Prop), A -> (A -> B) -> B",             
        "forall (A : Prop), A -> A",                           
        "forall (A B : Prop), A -> B -> A",                    
        "forall (A B : Prop), A -> A \\/ B",                  
        "forall (A B : Prop), A /\\ B -> A",                  
        "forall (A B : Prop), A /\\ B -> B /\\ A",            
        "forall (A B C : Prop), (A -> B) -> (B -> C) -> A -> C",
        "forall (A B : Prop), (A -> B) -> (B -> A) -> A <-> B",
        "forall (A B C : Prop), A /\\ (B \\/ C) -> (A /\\ B) \\/ (A /\\ C)" 
    ]
    
    dataset = []
    
    for i, thm in enumerate(theorems):
        print(f"[{i+1}/{len(theorems)}] Searching for proof of: {thm}")
        start_time = time.time()
        
        trajectory, stats = find_proof(server, thm, max_depth=14) # Increased depth slightly to accommodate rename_i steps
        
        if trajectory:
            time_taken = time.time() - start_time
            print(f"  -> SUCCESS! Found {len(trajectory)} steps in {time_taken:.2f}s")
            dataset.append({"theorem": thm, "trajectory": trajectory})
        else:
            print(f"  -> NO PROOF FOUND (expanded={stats['expanded']}, attempted={stats['attempted']}, max_depth_seen={stats['max_depth_seen']})")
            if stats["failures"]:
                print("  Most common tactic failures:")
                for fail_msg, count in stats["failures"].most_common(3):
                    print(f"    {count}x {fail_msg}")
            
    print("\n--- SAVING DATASET ---")
    os.makedirs("data", exist_ok=True)
    with open("data/training_proofs.json", "w") as f:
        json.dump(dataset, f, indent=4)
        
    print(f"Saved {len(dataset)}/{len(theorems)} successful proof trajectories to data/training_proofs.json")

if __name__ == "__main__":
    main()