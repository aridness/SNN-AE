import os

def find_data_dir():
    for root, _, files in os.walk("/kaggle/input"):
        if "background_for_training.h5" in files:
            return root
    return "./data"

DATA_DIR = find_data_dir()
OUT_DIR = "/kaggle/working/results" if os.path.exists("/kaggle/working") else "./results"
os.makedirs(OUT_DIR, exist_ok=True)