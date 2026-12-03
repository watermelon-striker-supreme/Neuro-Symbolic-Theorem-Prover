import pantograph
from pantograph.server import Server
import time

def run_proof():
    print("--- STARTING LEAN SERVER ---")
    server = Server()
    
                                                  
    theorem_prop = "forall (A B : Prop), A -> (A -> B) -> B"
    
    print(f"--- LOADING THEOREM ---")
    print(f"Proposition: {theorem_prop}")
    
                                                 
    state = server.goal_start(theorem_prop)
    print(f"\nInitial Goal: {state.goals[0]}")
    
    print("\n--- APPLYING TACTIC: 'intro A B h1 h2' ---")
                                                              
    state = server.goal_tactic(state, tactic="intro A B h1 h2")
    print(f"New Goal: {state.goals[0]}")
    
    print("\n--- APPLYING TACTIC: 'apply h2' ---")
                                       
    state = server.goal_tactic(state, tactic="apply h2")
    print(f"New Goal: {state.goals[0]}")
    
    print("\n--- APPLYING TACTIC: 'exact h1' ---")
                                             
    state = server.goal_tactic(state, tactic="exact h1")
    
    if state.is_solved:
        print("\n>>> PROOF COMPLETE! Lean has verified the logic. <<<")
    else:
        print("\nProof failed.")

if __name__ == "__main__":
    start_time = time.time()
    run_proof()
    print(f"\nTime taken: {time.time() - start_time:.2f} seconds")