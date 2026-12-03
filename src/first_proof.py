import pantograph
from pantograph.server import Server
import time

def run_proof():
    print("--- STARTING LEAN SERVER ---")
    server = Server()
    
    # Define the theorem directly as a proposition
    theorem_prop = "forall (A B : Prop), A -> (A -> B) -> B"
    
    print(f"--- LOADING THEOREM ---")
    print(f"Proposition: {theorem_prop}")
    
    # Initialize the proof state using goal_start
    state = server.goal_start(theorem_prop)
    print(f"\nInitial Goal: {state.goals[0]}")
    
    print("\n--- APPLYING TACTIC: 'intro A B h1 h2' ---")
    # Introduce the variables and hypotheses (removed goal_id)
    state = server.goal_tactic(state, tactic="intro A B h1 h2")
    print(f"New Goal: {state.goals[0]}")
    
    print("\n--- APPLYING TACTIC: 'apply h2' ---")
    # Apply the implication h2 (A -> B)
    state = server.goal_tactic(state, tactic="apply h2")
    print(f"New Goal: {state.goals[0]}")
    
    print("\n--- APPLYING TACTIC: 'exact h1' ---")
    # Use hypothesis h1 (A) to close the goal
    state = server.goal_tactic(state, tactic="exact h1")
    
    if state.is_solved:
        print("\n>>> PROOF COMPLETE! Lean has verified the logic. <<<")
    else:
        print("\nProof failed.")

if __name__ == "__main__":
    start_time = time.time()
    run_proof()
    print(f"\nTime taken: {time.time() - start_time:.2f} seconds")