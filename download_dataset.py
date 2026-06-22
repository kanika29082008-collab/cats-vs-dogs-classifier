"""
download_dataset.py — Download and prepare the Cats vs Dogs dataset.

Downloads the official Microsoft "Kaggle Cats and Dogs" dataset
(no Kaggle account needed) and organizes it into the data/cat/
and data/dog/ folder structure that train.py expects.

Run with:
    python download_dataset.py
"""

import os
import shutil
import zipfile
from urllib.request import urlretrieve

DATASET_URL = "https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip"
ZIP_PATH = "kagglecatsanddogs.zip"
EXTRACT_DIR = "_extracted"
DATA_DIR = "data"


def download():
    if os.path.exists(ZIP_PATH):
        print(f"{ZIP_PATH} already downloaded, skipping.")
        return
    print("Downloading dataset from Microsoft (~800MB, this will take a while)...")
    urlretrieve(DATASET_URL, ZIP_PATH)
    print("Download complete.")


def extract():
    if os.path.exists(EXTRACT_DIR):
        print(f"{EXTRACT_DIR} already exists, skipping extraction.")
        return
    print("Extracting zip file...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(EXTRACT_DIR)
    print("Extraction complete.")


def organize():
    if os.path.exists(DATA_DIR):
        print(f"{DATA_DIR} already exists, skipping organization.")
        return
    print("Organizing into data/cat/ and data/dog/ ...")
    os.makedirs(os.path.join(DATA_DIR, "cat"), exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, "dog"), exist_ok=True)

    src_cat = os.path.join(EXTRACT_DIR, "PetImages", "Cat")
    src_dog = os.path.join(EXTRACT_DIR, "PetImages", "Dog")

    for filename in os.listdir(src_cat):
        src = os.path.join(src_cat, filename)
        if os.path.getsize(src) > 0:
            shutil.copy(src, os.path.join(DATA_DIR, "cat", filename))

    for filename in os.listdir(src_dog):
        src = os.path.join(src_dog, filename)
        if os.path.getsize(src) > 0:
            shutil.copy(src, os.path.join(DATA_DIR, "dog", filename))

    print("Organization complete.")
    print(f"  cat images: {len(os.listdir(os.path.join(DATA_DIR, 'cat')))}")
    print(f"  dog images: {len(os.listdir(os.path.join(DATA_DIR, 'dog')))}")


if __name__ == "__main__":
    download()
    extract()
    organize()
    print("\nDone! You can now run: python train.py")