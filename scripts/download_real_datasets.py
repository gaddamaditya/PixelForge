"""
Download script for PixelForge real-world research datasets:
1. Kodak True Color Image Suite (768x512 uncompressed true-color photographic images)
2. DIV2K Validation High-Resolution (2K natural images)
"""

import os
import struct
import urllib.request
import zlib
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]
DATASETS_DIR = BASE_DIR / "datasets"
KODAK_DIR = DATASETS_DIR / "original" / "Kodak"
DIV2K_DIR = DATASETS_DIR / "original" / "DIV2K" / "DIV2K_valid_HR"

KODAK_DIR.mkdir(parents=True, exist_ok=True)
DIV2K_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

def download_kodak_subset(count=12):
    print(f"Downloading {count} Kodak photographic benchmark images (768x512)...")
    base_url = "https://raw.githubusercontent.com/lemire/kodakimagecollection/master"
    downloaded = 0
    for i in range(1, count + 1):
        filename = f"kodim{i:02d}.png"
        dest_path = KODAK_DIR / filename
        if dest_path.exists() and dest_path.stat().st_size > 1000:
            print(f"  [Already Exists] {filename} ({dest_path.stat().st_size} bytes)")
            downloaded += 1
            continue
        url = f"{base_url}/{filename}"
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
            with open(dest_path, "wb") as f:
                f.write(data)
            with Image.open(dest_path) as img:
                w, h = img.size
            print(f"  [Downloaded] {filename} -> {w}x{h} ({len(data)} bytes)")
            downloaded += 1
        except Exception as e:
            print(f"  [Error] Failed to download {filename}: {e}")
    return downloaded

def download_div2k_subset(target_count=5):
    print(f"Streaming {target_count} DIV2K 2K validation images from official ETH Zurich archive...")
    url = "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
    req = urllib.request.Request(url, headers=HEADERS)
    
    saved_count = 0
    # Stream in 1MB chunks and parse local file headers
    with urllib.request.urlopen(req, timeout=30) as resp:
        buffer = bytearray()
        while saved_count < target_count:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            buffer.extend(chunk)
            
            # Check for local file headers
            while len(buffer) >= 30:
                if buffer[:4] != b"PK\x03\x04":
                    # Scan for next PK header
                    next_pk = buffer.find(b"PK\x03\x04", 1)
                    if next_pk != -1:
                        del buffer[:next_pk]
                    else:
                        break
                
                if len(buffer) < 30:
                    break
                
                # Unpack local header
                # 0..4: PK\x03\x04
                # 4..6: version (2)
                # 6..8: flag (2)
                # 8..10: method (2)
                # 10..12: mod time (2)
                # 12..14: mod date (2)
                # 14..18: crc32 (4)
                # 18..22: compressed size (4)
                # 22..26: uncompressed size (4)
                # 26..28: filename length (2)
                # 28..30: extra length (2)
                method, _, _, crc, comp_size, uncomp_size, fn_len, extra_len = struct.unpack(
                    "<HHHIIIHH", buffer[8:30]
                )
                
                header_total = 30 + fn_len + extra_len
                total_needed = header_total + comp_size
                
                if len(buffer) < total_needed:
                    # Need more data in buffer
                    break
                
                fn_bytes = buffer[30:30 + fn_len]
                raw_filename = fn_bytes.decode("utf-8", errors="ignore")
                comp_data = buffer[header_total:total_needed]
                
                # Check if it's a PNG file (not a directory)
                if raw_filename.endswith(".png"):
                    base_name = Path(raw_filename).name
                    dest_file = DIV2K_DIR / base_name
                    
                    if method == 0:
                        file_bytes = bytes(comp_data)
                    elif method == 8:
                        file_bytes = zlib.decompress(bytes(comp_data), -15)
                    else:
                        file_bytes = None
                    
                    if file_bytes:
                        with open(dest_file, "wb") as f:
                            f.write(file_bytes)
                        with Image.open(dest_file) as img:
                            w, h = img.size
                        print(f"  [DIV2K Extracted] {base_name} -> {w}x{h} ({len(file_bytes)} bytes)")
                        saved_count += 1
                        if saved_count >= target_count:
                            break
                
                # Advance buffer past this file
                del buffer[:total_needed]

    print(f"Successfully obtained {saved_count} DIV2K 2K images.")
    return saved_count

if __name__ == "__main__":
    k_cnt = download_kodak_subset(12)
    d_cnt = download_div2k_subset(5)
    print(f"\nTotal real images downloaded: {k_cnt} Kodak + {d_cnt} DIV2K = {k_cnt + d_cnt} images.")
