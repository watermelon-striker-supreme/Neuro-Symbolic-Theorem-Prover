import sys
import os
import json
import random
from pantograph.server import Server
from collections import deque

def generate_tactics(state):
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
    add("rename_i h1")
    add("rename_i h1 h2")
    add("rename_i h1 h2 h3")
    add("rename_i h1 h2 h3 h4")
    
    if "=" in target: add("rfl")
    if any(op in target for op in ("∧", "/\\", "↔", "<->")):
        add("constructor")
        add("split")
    if any(op in target for op in ("∨", "\\/")):
        add("left")
        add("right")
        
    for variable in goal.variables:
        hyp_name = variable.name
        hyp_type = str(variable.t)
        if not hyp_name or hyp_type == "Prop" or "✝" in hyp_name: continue
        if "→" in hyp_type or "->" in hyp_type: add(f"apply {hyp_name}")
        add(f"exact {hyp_name}")
        if any(op in hyp_type for op in ("∧", "/\\")):
            add(f"rcases {hyp_name} with ⟨hA, hB⟩")
            add(f"cases {hyp_name}")
        if any(op in hyp_type for op in ("∨", "\\/")):
            add(f"rcases {hyp_name} with (hA | hB)")
            add(f"cases {hyp_name}")
    return tactics

def find_proof(server, theorem_prop, max_depth=15):
    initial_state = server.goal_start(theorem_prop)
    queue = deque([(initial_state, [], [])])
    visited = {str(initial_state)}
    
    while queue:
        current_state, action_path, state_path = queue.popleft()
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
            
        if len(action_path) >= max_depth: continue
            
        for tactic in generate_tactics(current_state):
            try:
                new_state = server.goal_tactic(current_state, tactic=tactic)
                new_state_str = str(new_state)
                if new_state_str in visited: continue
                visited.add(new_state_str)
                queue.append((new_state, action_path + [tactic], state_path + [str(current_state)]))
            except Exception:
                pass
    return None

def generate_tautology(depth=2):
    """Generates a guaranteed provable tautology using Not and proper wrapping."""
    if depth == 0:
        return random.choice(["A", "B", "C", "D", "E"])
        
    templates = [
        "P -> P",
        "P -> Q -> P",
        "(P -> Q) -> (Q -> R) -> P -> R",
        "P /\\ Q -> P",
        "P /\\ Q -> Q",
        "P -> P \\/ Q",
        "Q -> P \\/ Q",
        "(P \\/ Q) -> (Q \\/ P)",
        "P /\\ (Q \\/ R) -> (P /\\ Q) \\/ (P /\\ R)",
        "((P -> Q) /\\ (P -> R)) -> P -> (Q /\\ R)",
        "(P -> Q) -> (Not Q -> Not P)", 
        "P \\/ (Not P)"
    ]
    
    template = random.choice(templates)
    
    p = generate_tautology(depth - 1)
    q = generate_tautology(depth - 1)
    r = generate_tautology(depth - 1)
    
    def wrap(s):
                                                                                           
        if any(op in s for op in ("->", "/\\", "\\/", "Not", " ")):
            return f"({s})"
        return s
    
                                                                
    result = template.replace("P", wrap(p)).replace("Q", wrap(q)).replace("R", wrap(r))
    return result

if __name__ == "__main__":
    job_id = int(sys.argv[1])
    random.seed(job_id)
    
    server = Server()
    results = []
    
    for i in range(10):
        inner_formula = generate_tautology(depth=random.randint(1, 2))
        theorem = f"forall (A B C D E : Prop), {inner_formula}"
        
        trajectory = find_proof(server, theorem, max_depth=15)
        if trajectory:
            results.append({"theorem": theorem, "trajectory": trajectory})
            
    os.makedirs("../generated_data", exist_ok=True)
    with open(f"../generated_data/job_{job_id}.json", "w") as f:
        json.dump(results, f)