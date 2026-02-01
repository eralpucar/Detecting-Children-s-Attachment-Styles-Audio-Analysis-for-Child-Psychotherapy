import subprocess

print("Step 1: Preprocessing text data...")
subprocess.run(["python", "nlp/preprocessing.py"], check=True)

print("Step 2: Data augmentation (back translation)...")
subprocess.run(["python", "nlp/augmentation.py"], check=True)

print("Step 3: Classical ML pipeline...")
subprocess.run(["python", "models/ml_pipeline.py"], check=True)

print("Step 4: Transformer-based fine-tuning and evaluation...")
subprocess.run(["python", "models/finetune_and_evaluate_llms.py.py"], check=True)

print("StoryStemAnalysis Pipeline Complete")
