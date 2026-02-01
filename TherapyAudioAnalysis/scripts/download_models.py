import os
from huggingface_hub import snapshot_download
import whisper
from dotenv import load_dotenv
from pyannote.audio import Pipeline

load_dotenv()

hf_token = os.getenv("HF_TOKEN")

#model = whisper.load_model("medium", download_root="models/whisper_models").to("cuda")


#direkt olarak agirliklar inmiyor bunun icin user klasoru .cache uzerinden projedeki model klasorune kopyala
#windows uzerinde symlink hatasi veriyor run as administrator deyince cozuluyor?

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="pyannote/speaker-diarization",
    local_dir="../models/diarization",
    use_auth_token=hf_token,
    repo_type="model"
)

