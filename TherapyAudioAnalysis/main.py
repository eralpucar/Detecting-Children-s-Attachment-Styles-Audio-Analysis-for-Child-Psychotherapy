import os
import subprocess

# Modelleri indirmediysen indir, diarizationu cache dosyasından çekmen gerektiğine dikkat et
# subprocess.run(["python", "scripts/download_models.py"])

# Diarization + transcription
subprocess.run(["python", "scripts/voice_annotate.py"])

# merge segments
subprocess.run(["python", "scripts/merge_segments.py"])

# Llama labeling
subprocess.run(["python", "scripts/llama_labeler.py"])



print("Data Processing Complete")


subprocess.run(["python", "scripts/train_and_evaluate.py"], check=True)