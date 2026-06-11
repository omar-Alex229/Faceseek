"""
FaceSeek Dataset Preparation
Downloads and organises LFW / WIDER FACE / VGGFace2 subsets for indexing.
"""

import os
import urllib.request
import tarfile
import zipfile
import shutil
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class DatasetManager:
    """
    Provides helper methods for acquiring and preparing benchmark datasets.
    All datasets are stored under BASE_DIR with a uniform structure:
        data/<dataset_name>/<identity_label>/<image_file>
    """

    BASE_DIR = Path("data")

    # Public download URLs
    LFW_URL = "http://vis-www.cs.umass.edu/lfw/lfw-funneled.tgz"

    def __init__(self):
        self.BASE_DIR.mkdir(exist_ok=True)

    # ── LFW ───────────────────────────────────

    def prepare_lfw(self, max_identities: int = 100, min_images: int = 10) -> Path:
        """
        Downloads LFW and creates a subset containing identities with >= min_images photos.
        Returns path to prepared directory.
        """
        lfw_dir = self.BASE_DIR / "lfw"
        if lfw_dir.exists():
            logger.info("LFW already prepared.")
            return lfw_dir

        archive = self.BASE_DIR / "lfw-funneled.tgz"
        if not archive.exists():
            logger.info("Downloading LFW...")
            urllib.request.urlretrieve(self.LFW_URL, archive)

        logger.info("Extracting LFW...")
        with tarfile.open(archive) as tar:
            tar.extractall(self.BASE_DIR)

        raw_dir = self.BASE_DIR / "lfw_funneled"
        subset_dir = self.BASE_DIR / "lfw"
        subset_dir.mkdir(exist_ok=True)

        count = 0
        for identity_dir in sorted(raw_dir.iterdir()):
            if not identity_dir.is_dir():
                continue
            images = list(identity_dir.glob("*.jpg"))
            if len(images) >= min_images:
                dest = subset_dir / identity_dir.name
                shutil.copytree(identity_dir, dest, dirs_exist_ok=True)
                count += 1
            if count >= max_identities:
                break

        logger.info(f"LFW prepared: {count} identities → {subset_dir}")
        return subset_dir

    # ── Synthetic Demo Dataset ─────────────────

    def create_demo_dataset(self, n_identities: int = 10, n_images: int = 5) -> Path:
        """
        Creates a small synthetic dataset using OpenCV-drawn face approximations
        for quick demonstration without downloading large datasets.
        """
        import numpy as np
        import cv2

        demo_dir = self.BASE_DIR / "demo"
        demo_dir.mkdir(exist_ok=True)

        rng = np.random.default_rng(42)

        for pid in range(n_identities):
            identity_dir = demo_dir / f"person_{pid:03d}"
            identity_dir.mkdir(exist_ok=True)
            # Each image for the same identity has a stable base colour
            base_color = rng.integers(80, 220, 3, dtype=np.uint8)

            for img_id in range(n_images):
                img = np.ones((112, 112, 3), dtype=np.uint8) * 200
                # Skin-tone face oval
                cv2.ellipse(img, (56, 55), (35, 42), 0, 0, 360, base_color.tolist(), -1)
                # Eyes
                eye_y = 45 + rng.integers(-3, 3)
                cv2.circle(img, (42, eye_y), 5, (40,40,40), -1)
                cv2.circle(img, (70, eye_y), 5, (40,40,40), -1)
                # Mouth
                cv2.ellipse(img, (56, 72), (14, 7), 0, 0, 180, (120,60,60), 2)
                # Noise variation between images
                noise = rng.integers(-15, 15, img.shape, dtype=np.int16)
                img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                cv2.imwrite(str(identity_dir / f"img_{img_id:02d}.jpg"), img)

        logger.info(f"Demo dataset created: {n_identities} identities × {n_images} images → {demo_dir}")
        return demo_dir

    def dataset_stats(self, dataset_dir: str) -> dict:
        """Returns basic statistics about a prepared dataset directory."""
        root = Path(dataset_dir)
        exts = {'.jpg', '.jpeg', '.png', '.bmp'}
        identities = [d for d in root.iterdir() if d.is_dir()]
        total_images = sum(
            1 for d in identities for f in d.iterdir()
            if f.suffix.lower() in exts
        )
        return {
            "dataset_path": str(root),
            "num_identities": len(identities),
            "total_images": total_images,
            "avg_images_per_identity": round(total_images / max(len(identities), 1), 1)
        }
