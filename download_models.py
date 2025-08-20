import os
import requests
from tqdm import tqdm

# This is a placeholder script to guide the user on downloading the required models.
# The actual URLs are not provided in the project description, so these are placeholders.
# In a real scenario, these would point to the actual model files.

MODELS = {
    "gesture_recognition_model.h5": "https://example.com/models/gesture_recognition_model.h5",
    "label_encoder.pkl": "https://example.com/models/label_encoder.pkl",
    "emg_model.pkl": "https://example.com/models/emg_model.pkl",
    "emg_pca.pkl": "https://example.com/models/emg_pca.pkl",
    "intent_model.h5": "https://example.com/models/intent_model.h5",
    "intent_label_encoder.pkl": "https://example.com/models/intent_label_encoder.pkl",
    "context_model.h5": "https://example.com/models/context_model.h5",
    # Hugging Face models are usually downloaded automatically by the transformers library,
    # but we can include instructions for pre-downloading if needed.
    # "language_model": "gpt2", # Example
}

def download_file(url, destination):
    """Downloads a file from a URL to a destination, with a progress bar."""
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        total_size = int(response.headers.get('content-length', 0))

        with open(destination, 'wb') as f, tqdm(
            desc=destination,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))
        print(f"Downloaded {destination} successfully.")
    except Exception as e:
        print(f"Failed to download {destination} from {url}. Reason: {e}")
        print("Please download it manually and place it in the 'models' directory.")

def main():
    print("--- NeuroScribe Model Downloader ---")
    print("This script will attempt to download the necessary models for the NeuroScribe project.")
    print("NOTE: The URLs are placeholders. You will need to replace them with the actual URLs.")

    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)

    for filename, url in MODELS.items():
        destination = os.path.join('models', filename)
        if not os.path.exists(destination):
            print(f"\nDownloading {filename}...")
            download_file(url, destination)
        else:
            print(f"\nModel {filename} already exists. Skipping.")

    print("\n--- Language Model ---")
    print("The language model (e.g., 'gpt2') is typically downloaded automatically by the 'transformers' library on first use.")
    print("If you want to pre-download it, you can use the following Python code:")
    print("from transformers import AutoModelForCausalLM, AutoTokenizer")
    print("model_name = 'gpt2'")
    print("AutoModelForCausalLM.from_pretrained(model_name)")
    print("AutoTokenizer.from_pretrained(model_name)")

    print("\nModel download process finished.")

if __name__ == "__main__":
    main()
