import os
import json
from pydub import AudioSegment
from pyannote.audio import Pipeline
import whisper
from pydub.utils import which
import torch

# https://ffmpeg.org/download.html localde indirilmis olmasi gerekiyor normalde env variable uzerinden path eklenir ama bu da calisir
os.environ["PATH"] += os.pathsep + r"C:\Users\zyyar\ffmpeg-7.1.1-essentials_build\bin"

print(f"ffmpeg found? {which('ffmpeg')}")
print(f"ffprobe found? {which('ffprobe')}")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)



WHISPER_MODEL_PATH = "../models/whisper_models"
DIARIZATION_MODEL_PATH = "../models/diarization"
INPUT_AUDIO_DIR = "../data/input_audio"
OUTPUT_JSON_DIR = "../data/output_segments"

def convert_to_wav(file_path):
    audio = AudioSegment.from_file(file_path)
    wav_path = file_path.rsplit('.', 1)[0] + ".wav"
    audio.export(wav_path, format="wav")
    return wav_path

def run_diarization(wav_path):
    pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL_PATH)
    #pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization", use_auth_token=" ")
    diarization = pipeline(wav_path)
    return diarization

def run_transcription(wav_path):
    model = whisper.load_model("medium", download_root=WHISPER_MODEL_PATH)
    result = model.transcribe(wav_path, word_timestamps=True)
    return result

def merge_diarization_and_transcription(diarization, transcription):
    segments = []

    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segment_start = turn.start
        segment_end = turn.end

        text = ""
        for segment in transcription["segments"]:
            if segment["start"] >= segment_start and segment["end"] <= segment_end:
                text += segment["text"].strip() + " "

        segments.append({
            "speaker": speaker,
            "start": segment_start,
            "end": segment_end,
            "text": text.strip()
        })

    return segments

def save_segments_to_json(segments, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(segments, f, indent=2, ensure_ascii=False)

# --- Main Pipeline ---
def main():
    os.makedirs(OUTPUT_JSON_DIR, exist_ok=True)

    for filename in os.listdir(INPUT_AUDIO_DIR):
        if filename.endswith((".mp3", ".m4a", "MP3")):
            audio_path = os.path.join(INPUT_AUDIO_DIR, filename)
            print(f" Processing {filename}...")

            wav_path = convert_to_wav(audio_path)
            diarization = run_diarization(wav_path)
            transcription = run_transcription(wav_path)
            merged_segments = merge_diarization_and_transcription(diarization, transcription)

            json_filename = os.path.splitext(filename)[0] + ".json"
            output_path = os.path.join(OUTPUT_JSON_DIR, json_filename)
            save_segments_to_json(merged_segments, output_path)

            print(f"[✔] {len(merged_segments)} segments saved to '{output_path}'")

if __name__ == "__main__":
    main()
