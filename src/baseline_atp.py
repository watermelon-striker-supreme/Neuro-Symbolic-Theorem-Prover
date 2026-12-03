import pantograph
from pantograph.server import Server
from collections import deque
import time

def generate_tactics(state):
    """Generates candidate tactics by parsing the string representation of the goal."""
    tactics = []
    
    if not state.goals:
        return tactics
        
    goal = state.goals[0]
    goal_str = str(goal)
    
                                                 
    for line in goal_str.split('\n'):
        if ' : ' in line and '⊢' not in line:
            parts = line.split(' : ')
            hyp_name = parts[0].strip()
            hyp_type = parts[1].strip()
            
                                                                       
            if "→" in hyp_type or "->" in hyp_type:
                tactics.append(f"apply {hyp_name}")
                                                              
            tactics.append(f"exact {hyp_name}")

                                            
    tactics.extend(["intro", "intro A B h1 h2", "assumption", "constructor", "split", "rfl"])
    
                                  
    return list(set(tactics))

def baseline_atp():
    print("--- STARTING BASELINE ATP (BFS) ---")
    server = Server()
    
    theorem_prop = "forall (A B : Prop), A -> (A -> B) -> B"
    print(f"Target: {theorem_prop}\n")
    
    initial_state = server.goal_start(theorem_prop)
    
    queue = deque([(initial_state, [])])
    visited = set()
    
    max_depth = 12
    states_explored = 0
    
    start_time = time.time()
    
    while queue:
        current_state, path = queue.popleft()
        states_explored += 1
        
                           
        if current_state.is_solved:
            print("\n>>> PROOF FOUND! <<<")
            for i, step in enumerate(path):
                print(f"Step {i+1}: {step}")
            print(f"\nStates Explored: {states_explored}")
            print(f"Time taken: {time.time() - start_time:.2f} seconds")
            return
            
        if len(path) >= max_depth:
            continue
            
                                        
        state_hash = str(current_state.goals)
        if state_hash in visited:
            continue
        visited.add(state_hash)
            
        candidate_tactics = generate_tactics(current_state)
        
        for tactic in candidate_tactics:
            try:
                                              
                new_state = server.goal_tactic(current_state, tactic=tactic)
                queue.append((new_state, path + [tactic]))
            except Exception:
                                                                                          
                pass
                
    print(">>> FAILED TO FIND PROOF WITHIN DEPTH LIMIT <<<")

if __name__ == "__main__":
    baseline_atp()