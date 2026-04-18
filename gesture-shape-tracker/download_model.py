"""
download_model.py — Helper script to download the MediaPipe Hand Landmarker model.

Downloads the 'hand_landmarker.task' file from Google's GCS if it does
not already exist in the project directory.
"""

import os
import urllib.request
from rich.console import Console

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"

console = Console()

def download_if_missing():
    """Download the hand landmarker model if it's missing."""
    if not os.path.exists(MODEL_PATH):
        console.print(f"[bold yellow]Model file '{MODEL_PATH}' missing.[/]")
        console.print(f"Downloading from: [cyan]{MODEL_URL}[/]")
        
        try:
            # Simple progress reporting
            def report(block_num, block_size, total_size):
                if total_size > 0:
                    percent = min(100, int(block_num * block_size * 100 / total_size))
                    print(f"\rDownloading: {percent}%", end="")

            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook=report)
            print("\n")
            console.print("[bold green]Download complete.[/]")
        except Exception as e:
            console.print(f"[bold red]Failed to download model: {e}[/]")
            return False
    else:
        pass
    return True

if __name__ == "__main__":
    download_if_missing()
