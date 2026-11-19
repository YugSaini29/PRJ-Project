import json
from pathlib import Path

def create_notebook():
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# VisionGuard — CCTV Violence & Altercation Detection (Kaggle Training)\n",
                    "This notebook trains a spatiotemporal deep learning model (`R(2+1)D-18` pretrained on Kinetics-400) on the **SCVD (Surveillance Camera Violence Detection)** dataset.\n",
                    "\n",
                    "### Target Classes:\n",
                    "- `0`: **Normal**\n",
                    "- `1`: **Violence** (Physical Altercation / Fighting)\n",
                    "- `2`: **Weaponized** (Violence involving weapons)"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 1. Verify GPU availability (Ensure GPU accelerator is enabled in Kaggle Settings)\n",
                    "import torch\n",
                    "print('CUDA Available:', torch.cuda.is_available())\n",
                    "if torch.cuda.is_available():\n",
                    "    print('GPU Device:', torch.cuda.get_device_name(0))\n",
                    "    print('VRAM:', round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), 'GB')"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 2. Extract dataset (if uploaded as data.zip or located in /kaggle/input)\n",
                    "import os, zipfile, shutil\n",
                    "from pathlib import Path\n",
                    "\n",
                    "# Check if data is already in working directory or /kaggle/input\n",
                    "if not Path('data/SCVD').exists():\n",
                    "    # Check for zip file\n",
                    "    zip_candidates = list(Path('.').glob('*.zip')) + list(Path('/kaggle/input').rglob('*.zip'))\n",
                    "    if zip_candidates:\n",
                    "        print(f'Extracting {zip_candidates[0]}...')\n",
                    "        with zipfile.ZipFile(zip_candidates[0], 'r') as zip_ref:\n",
                    "            zip_ref.extractall('data')\n",
                    "        print('Extracted successfully!')\n",
                    "    else:\n",
                    "        print('Looking for direct dataset in /kaggle/input...')\n",
                    "        scvd_input = list(Path('/kaggle/input').rglob('*SCVD_converted_sec_split*'))\n",
                    "        if scvd_input:\n",
                    "            print(f'Found dataset at {scvd_input[0]}')\n",
                    "print('Dataset ready.')"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 3. Clone or setup project code & manifest\n",
                    "!python scripts/create_dataset_manifests.py"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 4. Launch Training (5 Epochs with Mixed Precision & Cosine Annealing)\n",
                    "!python train.py --epochs 5 --batch_size 16 --lr 3e-4 --num_workers 2 --save_dir checkpoints"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 5. Run Detection Test on an Unseen Test Video\n",
                    "!python detect.py --source data/SCVD/SCVD_converted/Test/Violence/t_v001_converted.avi --weights checkpoints/best_model.pt --output output_test_violence.mp4\n",
                    "print('Inference complete! Output saved to output_test_violence.mp4')"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 6. Download Model Weights Checkpoint\n",
                    "from IPython.display import FileLink\n",
                    "FileLink('checkpoints/best_model.pt')"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    out_dir = Path("notebooks")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "train_on_kaggle.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Created notebook at {out_path}")

if __name__ == "__main__":
    create_notebook()
