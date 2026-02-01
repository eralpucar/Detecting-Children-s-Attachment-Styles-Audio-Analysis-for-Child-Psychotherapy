import os
import json
import pandas as pd

SEGMENTS_DIR = "../data/output_segments"
# Sadece bu dosya adlarında speaker_1 çocuk
SPEAKER1_CHILD_FILES = ["DA", "PK"]

dfs = []
for filename in os.listdir(SEGMENTS_DIR):
    if filename.endswith(".json"):
        filepath = os.path.join(SEGMENTS_DIR, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                df = pd.DataFrame(data)

                if "speaker" not in df.columns or "text" not in df.columns:
                    print(f"Hatalı format: {filename}")
                    continue

                # Dosya adına göre çocuk speaker'ı seç
                child_speaker = "speaker_1" if any(key in filename for key in SPEAKER1_CHILD_FILES) else "speaker_0"

                # Sadece çocuğun konuşmaları
                df = df[df["speaker"] == child_speaker]

                dfs.append(df)

            except Exception as e:
                print(f" JSON okunamadı: {filename} -> {e}")

if dfs:
    merged = pd.concat(dfs, ignore_index=True)
    merged = merged.drop_duplicates(subset=["text"])
    merged.to_csv("merged.csv", index=False)
    print(f" {len(merged)} line saved on merged.csv.")
else:
    print(" geçerli segment dosyası bulunamadı.")
