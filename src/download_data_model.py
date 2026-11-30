import os
import shutil
import zipfile
import requests
import argparse
from tqdm import tqdm
from typing import List
from pathlib import Path
from huggingface_hub import snapshot_download

# NOTE: set your Kaggle username and API key as environment variables before running this script
os.environ['KAGGLE_USERNAME'] = 'USERNAME'
os.environ['KAGGLE_KEY'] = 'KAGGLE_KEY'

import kagglehub
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()


ROOT_DIR = Path(__file__).parent.parent.resolve()
DATA_DIR = ROOT_DIR / "data" / "AOUT"
MODEL_DIR = ROOT_DIR / "model"
EMOVONALMENTE_DIR = DATA_DIR / "emovonalmente"

DOWNLOAD_DICT = {
    "hf_model": {
        "hf_id": "justivanr/wav2vec2",
        "output_dir": MODEL_DIR,
        },
    "emovo": {
        "kaggle_id": "sourabhy/emovo-italian-ser-dataset",
        "output_dir": DATA_DIR,
        },
    "emozionalmente": {
        "kaggle_id": "clater/emozionalmente",
        "output_dir": DATA_DIR,
        "zenodo_url": "https://zenodo.org/records/6569824/files/emozionalmente_dataset.zip?download=1"
        },
}


def download_hf_model(
    repo_id: str = None,
    output_dir: str | Path = None,
    revision: str = "main",
):
    
    if repo_id is None:
        repo_id = DOWNLOAD_DICT["hf_model"]["hf_id"]
        print(f"No model specified. Defaulting to: {repo_id}")
    
    output_dir = Path(output_dir) if output_dir is not None else DOWNLOAD_DICT["hf_model"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=repo_id, revision=revision, local_dir=output_dir, local_dir_use_symlinks=False,
    )
    print(f"Model downloaded to: {output_dir.resolve()}")


def download_kaggle_datasets(
    datasets: List[str] = None,
    output_dir: str | Path = None,
):    
    
    if datasets is None:
        datasets = ["emovo"]
        print(f"No datasets specified. Defaulting to: {datasets}")
 
    out_paths = []
    for dataset in tqdm(datasets, desc="Downloading Kaggle datasets"):
        dataset_output_dir = Path(output_dir) if output_dir is not None else DOWNLOAD_DICT[dataset]["output_dir"]
        dataset_output_dir.mkdir(parents=True, exist_ok=True)
        try:
            path = kagglehub.dataset_download(DOWNLOAD_DICT[dataset]["kaggle_id"], output_dir=dataset_output_dir)
            out_paths.append(path)
        except Exception as e:
            print(f"Error downloading {dataset}: {e}")
        finally:
            remove_complete_marker(dataset_output_dir)
 
    print(f"{datasets} datasets downloaded to: {out_paths}")

 
def remove_complete_marker(base_dir: str | Path):
    """
    Remove the '.complete' marker file/folder that kagglehub leaves behind
    in the (grand)parent of the requested output_dir after a download.
    Searches base_dir and its parents up to the current working/project root,
    since kagglehub can place it a level or two above the dataset folder.
    """
    base_dir = Path(base_dir).resolve()
    # Only check the dir itself and its immediate parent, kagglehub doesn't nest it any deeper than that
    for candidate_dir in [base_dir, base_dir.parent]:
        marker = candidate_dir / ".complete"
        if marker.exists():
            if marker.is_dir():
                shutil.rmtree(marker)
            else:
                marker.unlink()
            print(f"Removed leftover marker: {marker}")


def download_zenodo_dataset(
    url: str = None,
    output_dir: str | Path = None,
    zip_name: str = None,
    remove_macosx: bool = True,
    remove_zip_after_extract: bool = True,
):
    """
    Download a dataset zip file from Zenodo, extract it, and optionally
    remove the __MACOSX folder that macOS zip archives often contain.
    """
 
    if url is None:
        url = DOWNLOAD_DICT["emozionalmente"]["zenodo_url"]
 
    output_dir = Path(output_dir) if output_dir is not None else Path(DOWNLOAD_DICT["emozionalmente"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
 
    if zip_name is None:
        # Derive the filename from the URL path itself (ignoring any ?download=1 query string)
        from urllib.parse import urlparse
        zip_name = Path(urlparse(url).path).name
 
    zip_path = output_dir / zip_name
 
    # Stream download with a progress bar
    print(f"Downloading Zenodo dataset from: {url}")
    with requests.get(url, stream=True) as response:
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))
        with open(zip_path, "wb") as f, tqdm(
            desc=f"Downloading {zip_name}",
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
 
    print(f"Download complete: {zip_path}")
 
    # Extract
    print(f"Extracting {zip_path} to {output_dir}...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(output_dir)
    print("Extraction complete.")
 
    # Remove __MACOSX folder(s) if present
    if remove_macosx:
        for macosx_dir in output_dir.rglob("__MACOSX"):
            if macosx_dir.is_dir():
                shutil.rmtree(macosx_dir)
                print(f"Removed: {macosx_dir}")
 
    # Remove the zip file after extracting, if requested
    if remove_zip_after_extract:
        zip_path.unlink(missing_ok=True)
        print(f"Removed zip file: {zip_path}")
 
    print(f"Emozionalmente dataset ready at: {output_dir.resolve()}")
    return output_dir
 
 
def parse_args():
 
    parser = argparse.ArgumentParser(description="Download Hugging Face model and Kaggle/Zenodo datasets.")
    parser.add_argument(
        "--hf_model_repo_id", type=str, default=DOWNLOAD_DICT["hf_model"]["hf_id"], help="Hugging Face model repository ID.",
        )
    parser.add_argument(
        "--hf_model_output_dir", type=str, default=DOWNLOAD_DICT["hf_model"]["output_dir"], help="Output directory for the Hugging Face model.",
        )
    parser.add_argument(
        "--kaggle_dataset_ids", type=str, nargs='+', default=["emovo"], help="Kaggle dataset ID(s). Default: [\"emovo\"].",
        )
    parser.add_argument(
        "--kaggle_dataset_base_output_dir", type=str, default=DATA_DIR, help=f"Output directory for the Kaggle dataset. Default: {DATA_DIR}.",
        )
    parser.add_argument(
        "--zenodo_url", type=str, default=DOWNLOAD_DICT["emozionalmente"]["zenodo_url"], help="Zenodo URL for the emozionalmente dataset zip.",
        )
    parser.add_argument(
        "--zenodo_output_dir", type=str, default=DOWNLOAD_DICT["emozionalmente"]["output_dir"], help="Output directory for the emozionalmente dataset.",
        )
    return parser.parse_args()

 
if __name__ == "__main__":
    
    args = parse_args()
    print(f"Will download:\n"
          f"- Hugging Face model from: {args.hf_model_repo_id} to {args.hf_model_output_dir}\n"
          f"- Kaggle dataset(s) from: {args.kaggle_dataset_ids} to {args.kaggle_dataset_base_output_dir}\n"
          f"- Emozionalmente dataset from Zenodo ({args.zenodo_url}) to {args.zenodo_output_dir}."
          )
 
    # Check if the output directories exist, if not create them
    os.makedirs(args.hf_model_output_dir, exist_ok=True)
    os.makedirs(args.kaggle_dataset_base_output_dir, exist_ok=True)
    os.makedirs(args.zenodo_output_dir, exist_ok=True)
 
    # HF model
    download_hf_model(
        repo_id=args.hf_model_repo_id,
        output_dir=args.hf_model_output_dir,
    )
 
    # Kaggle dataset(s)
    download_kaggle_datasets(
        datasets=args.kaggle_dataset_ids, 
        output_dir=args.kaggle_dataset_base_output_dir,
    )
 
    # Emozionalmente dataset from Zenodo
    download_zenodo_dataset(
        url=args.zenodo_url,
        output_dir=args.zenodo_output_dir,
    )
 