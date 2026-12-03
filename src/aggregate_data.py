import glob
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    all_trajectories = []
                                            
    files = glob.glob(os.path.join(BASE_DIR, "generated_data_neural", "job_*.json"))
    
    for filepath in files:
        with open(filepath, "r") as f:
            data = json.load(f)
            all_trajectories.extend(data)
            
    print(f"Merged {len(files)} job files.")
    print(f"Total successful proofs: {len(all_trajectories)}")
    
                                      
    flat_data = []
    for item in all_trajectories:
        for step in item["trajectory"]:
            flat_data.append(step)
            
                                     
    with open(os.path.join(BASE_DIR, "data", "massive_training_set.json"), "w") as f:
        json.dump(flat_data, f, indent=4)
        
    print(f"Saved {len(flat_data)} training steps to data/massive_training_set.json")