"""CLI для массовой обработки документов из Google Drive."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Digital Inspector batch runner")
    parser.add_argument("--gdrive", required=True, help="Google Drive folder URL")
    parser.add_argument("--download_dir", default="data/", help="Directory to store downloaded files")
    parser.add_argument("--output", default="results.json", help="Path to JSON output file")
    parser.add_argument("--workers", type=int, default=4, help="Number of worker processes")
    args = parser.parse_args()

    from src.gdrive.downloader import download_gdrive_folder
    from src.batch.runner import run_batch

    download_dir = Path(args.download_dir).expanduser().resolve()
    download_dir.mkdir(parents=True, exist_ok=True)

    download_gdrive_folder(args.gdrive, str(download_dir))
    run_batch(
        input_dir=str(download_dir),
        output_json=args.output,
        num_workers=args.workers,
    )


if __name__ == "__main__":
    main()

