"""
download_images.py
-------------------
Downloads free, royalty-free images from Lorem Picsum (https://picsum.photos)
into an 'images/' folder, ready to use for training the colorizer.

No API key needed. Picsum serves random photos from Unsplash contributors.

Usage:
    python download_images.py
    python download_images.py --count 300 --size 256
"""

import os
import argparse
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed


def download_one(args):
    idx, size, out_dir = args
    # Adding ?random=idx forces Picsum to serve a different image each time
    url = f"https://picsum.photos/{size}/{size}?random={idx}"
    out_path = os.path.join(out_dir, f"img_{idx:04d}.jpg")

    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        with open(out_path, "wb") as f:
            f.write(resp.content)
        return idx, True, None
    except Exception as e:
        return idx, False, str(e)


def main():
    parser = argparse.ArgumentParser(description="Download free images for training.")
    parser.add_argument("--count", type=int, default=200, help="Number of images to download")
    parser.add_argument("--size", type=int, default=128, help="Image width/height in pixels")
    parser.add_argument("--out", type=str, default="images", help="Output folder")
    parser.add_argument("--workers", type=int, default=8, help="Parallel download threads")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print(f"Downloading {args.count} images ({args.size}x{args.size}) into '{args.out}/'...")

    tasks = [(i, args.size, args.out) for i in range(1, args.count + 1)]
    success_count = 0
    failed = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(download_one, t) for t in tasks]
        for i, future in enumerate(as_completed(futures), start=1):
            idx, ok, err = future.result()
            if ok:
                success_count += 1
            else:
                failed.append((idx, err))
            if i % 20 == 0 or i == args.count:
                print(f"  {i}/{args.count} processed...")

    print(f"\nDone. {success_count}/{args.count} images downloaded successfully to '{args.out}/'.")
    if failed:
        print(f"{len(failed)} downloads failed (network hiccups are normal, just re-run to fill gaps):")
        for idx, err in failed[:5]:
            print(f"   img_{idx:04d}: {err}")
        if len(failed) > 5:
            print(f"   ...and {len(failed) - 5} more")


if __name__ == "__main__":
    main()
