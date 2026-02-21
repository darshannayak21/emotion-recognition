"""
Downloads necessary pretrained models upon first execution.
"""
import os
import requests
from tqdm import tqdm
import src.config as cfg

def download_file(url: str, output_path: str):
    """
    Downloads a file from a URL with a progress bar.
    """
    if os.path.exists(output_path):
        print(f"[INFO] Model {output_path} already exists. Skipping download.")
        return

    print(f"[INFO] Downloading model from {url} to {output_path}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    total_size = int(response.headers.get('content-length', 0))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'wb') as file, tqdm(
        desc=os.path.basename(output_path),
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            bar.update(size)
    print("[INFO] Download complete.")

def ensure_models_exist():
    """
    Ensure all required ONNX models are present in the models directory.
    """
    os.makedirs(cfg.MODELS_DIR, exist_ok=True)
    emotion_model_path = os.path.join(cfg.MODELS_DIR, cfg.EMOTION_MODEL_FILENAME)
    download_file(cfg.EMOTION_MODEL_URL, emotion_model_path)

if __name__ == "__main__":
    ensure_models_exist()
