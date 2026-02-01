import os
import json
import pandas as pd
import requests
import torch
from tqdm import tqdm

CSV_PATH = "../data/merged.csv"
CHECKPOINT_PATH = "etiketler.json"
OUTPUT_PATH = "../data/metinler_etiketlenmiş.csv"
OLLAMA_ENDPOINT = "http://localhost:11434/v1/chat/completions"
LLAMA_MODEL = "llama3.2:latest"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)

system_msg = {
    "role": "system",
    "content": (
    "Sen bir Türkçe dil bilimci ve psikoloji uzmanısın.\n\n"
    "Görevin, verilen kısa bir metindeki (çocuk terapi seanslarına ait) baskın duygunun olumlu (Positive), olumsuz (Negative) ya da nötr (Nötr) olduğunu belirlemektir.\n\n"
    "Seçebileceğin duygu sınıfları şunlardır:\n"
    "- Positive\n"
    "- Negative\n"
    "- Nötr\n\n"
    "Kurallar:\n"
    "- Yalnızca yukarıdaki sınıf isimlerinden birini cevap olarak ver.\n"
    "- Hiçbir açıklama yapma, sadece sınıf adını yaz.\n\n"
    "Örnekler:\n"
    "Metin: \"Bugün hayatımın en mutlu günlerinden biri!\"\n"
    "Cevap: Positive\n\n"
    "Metin: \"Bunu başarabileceğime tüm kalbimle inanıyorum.\"\n"
    "Cevap: Positive\n\n"
    "Metin: \"Seni düşündükçe içim sıcacık oluyor.\"\n"
    "Cevap: Positive\n\n"
    "Metin: \"Bu söylediklerine çok sinirlendim.\"\n"
    "Cevap: Negative\n\n"
    "Metin: \"Bugün kendimi çok yalnız ve üzgün hissediyorum.\"\n"
    "Cevap: Negative\n\n"
    "Metin: \"Bu kadar emek verip sonunda başarısız olmak beni çok hayal kırıklığına uğrattı.\"\n"
    "Cevap: Negative\n\n"
    "Metin: \"Gece dışarı çıkmaya korkuyorum.\"\n"
    "Cevap: Negative\n\n"
    "Metin: \"Bugün hava ılımandı ve dışarı çıktım.\"\n"
    "Cevap: Nötr\n\n"
    "Metin: \"Kalemimi çantamda buldum.\"\n"
    "Cevap: Nötr\n"
    )
}

df = pd.read_csv(CSV_PATH)
texts = df["Text"].dropna().unique().tolist()

# Daha önceki etiketler
if os.path.exists(CHECKPOINT_PATH):
    with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
        text2label = json.load(f)
else:
    text2label = {}

# Henüz etiketlenmeyenler
remaining_texts = [t for t in texts if t not in text2label]

# === Etiketleme döngüsü
for i, text in tqdm(enumerate(remaining_texts), total=len(remaining_texts), desc="Etiketleniyor"):
    try:
        response = requests.post(OLLAMA_ENDPOINT, json={
            "model": LLAMA_MODEL,
            "messages": [
                system_msg,
                {"role": "user", "content": f"Bu metindeki baskın duyguyu belirle:\n\n{text}"}
            ]
        })

        result = response.json()
        label = result["choices"][0]["message"]["content"].strip()
        text2label[text] = label

        # Her 50'de bir checkpoint
        if (i + 1) % 50 == 0:
            with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
                json.dump(text2label, f, ensure_ascii=False, indent=2)

    except Exception as e:
        print(f" Hata: {e}")
        break

# === Sonuçları ekle
df["predicted_label"] = df["Text"].map(text2label)
df.to_csv(OUTPUT_PATH, index=False)
print(f"Etiketleme tamamlandı: {OUTPUT_PATH}")
