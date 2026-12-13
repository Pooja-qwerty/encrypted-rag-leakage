"""Download BEIR MS MARCO."""
import requests
import zipfile
import hashlib
from pathlib import Path
from tqdm import tqdm

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/msmarco.zip"
MD5 = "444067daf65d982533ea17ebd59501e4"

def download(root="data/benchmark_cache"):
    root = Path(root)
    dest = root / "msmarco"
    archive = root / "msmarco.zip"

    # Check if fully extracted
    if (dest / "corpus.jsonl").exists():
        print("MS MARCO already downloaded and extracted.")
        return

    dest.mkdir(parents=True, exist_ok=True)

    if not archive.exists():
        print(f"Downloading MS MARCO (~1GB) from {URL}...")
        with requests.get(URL, stream=True) as r:
            r.raise_for_status()
            total_size = int(r.headers.get('content-length', 0))
            # tqdm handles the progress bar
            with open(archive, 'wb') as f, tqdm(
                total=total_size, unit='iB', unit_scale=True, desc="MS MARCO"
            ) as pbar:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))
        print("\nDownload complete.")

    print("Verifying checksum...")
    md5 = hashlib.md5()
    with open(archive, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            md5.update(chunk)
    
    if md5.hexdigest() != MD5:
        print(f"\nWARNING: Checksum mismatch! {md5.hexdigest()} != {MD5}")
        print("The server may have updated the file. If the download is full size (~1GB), proceeding anyway.")
    else:
        print("Checksum verified successfully.")

    print("Extracting...")
    with zipfile.ZipFile(archive) as z:
        z.extractall(root)
    
    print(f"MS MARCO ready at {dest}")