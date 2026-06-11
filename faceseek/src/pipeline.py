"""
FaceSeek - AI-Based Face Search Engine
Core Pipeline: Detection → Preprocessing → Embedding → FAISS Retrieval
"""

import os
import time
import json
import numpy as np
import cv2
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 1. Face Detection Module (YOLOv8)
# ─────────────────────────────────────────────

class FaceDetector:
    """
    Wraps YOLOv8 for face detection.
    Falls back to DeepFace RetinaFace when ultralytics or weights are unavailable.
    """

    def __init__(self, model_path: str = "models/yolov8n-face.pt", conf_threshold: float = 0.5):
        self.conf_threshold = conf_threshold
        self._model = None
        self._backend = None

        # Resolve paths dynamically to handle running from different dirs
        resolved_path = Path(model_path)
        if not resolved_path.exists():
            # try checking parent/sibling models folder
            sibling_path = Path(__file__).parent.parent / "models" / "yolov8n-face.pt"
            root_path = Path("c:/Users/hp/Desktop/FaceSeek/models/yolov8n-face.pt")
            if sibling_path.exists():
                resolved_path = sibling_path
            elif root_path.exists():
                resolved_path = root_path

        if not resolved_path.exists():
            logger.warning(f"FaceDetector: Weights file not found. Using DeepFace RetinaFace fallback.")
            self._backend = "retinaface"
        else:
            try:
                from ultralytics import YOLO
                self._model = YOLO(str(resolved_path))
                self._backend = "yolov8"
                logger.info(f"FaceDetector: YOLOv8 backend loaded using {resolved_path}.")
            except Exception as e:
                logger.warning(f"FaceDetector: YOLOv8 failed to load ({e}). Using DeepFace RetinaFace fallback.")
                self._backend = "retinaface"

    def detect(self, image: np.ndarray) -> list[dict]:
        """
        Returns list of dicts: {bbox: [x1,y1,x2,y2], confidence: float, face_crop: np.ndarray}
        """
        if self._backend == "yolov8":
            return self._detect_yolo(image)
        return self._detect_retinaface(image)

    def _detect_yolo(self, image: np.ndarray) -> list[dict]:
        results = self._model(image, conf=self.conf_threshold, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                crop = image[y1:y2, x1:x2]
                if crop.size > 0:
                    detections.append({"bbox": [x1, y1, x2, y2], "confidence": conf, "face_crop": crop})
        return detections

    def _detect_retinaface(self, image: np.ndarray) -> list[dict]:
        detections = []
        try:
            from deepface import DeepFace
            # Extract faces using RetinaFace
            faces = DeepFace.extract_faces(
                img_path=image,
                detector_backend="retinaface",
                enforce_detection=False
            )
            for face_obj in faces:
                area = face_obj["facial_area"]
                conf = face_obj["confidence"]
                x, y, w, h = area["x"], area["y"], area["w"], area["h"]
                x2, y2 = x + w, y + h
                crop = image[y:y2, x:x2]
                if crop.size > 0:
                    detections.append({"bbox": [x, y, x2, y2], "confidence": conf, "face_crop": crop})
        except Exception as e:
            logger.error(f"FaceDetector: RetinaFace detection failed: {e}")
        return detections


# ─────────────────────────────────────────────
# 2. Face Preprocessing
# ─────────────────────────────────────────────

class FacePreprocessor:
    """Aligns, resizes, and normalizes face crops for ArcFace."""

    TARGET_SIZE = (112, 112)

    def preprocess(self, face_crop: np.ndarray) -> np.ndarray:
        """Returns uint8 BGR image of shape (112, 112, 3) ready for ArcFace."""
        resized = cv2.resize(face_crop, self.TARGET_SIZE, interpolation=cv2.INTER_LINEAR)
        if len(resized.shape) == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        return resized


# ─────────────────────────────────────────────
# 3. Embedding Extraction (ArcFace via DeepFace)
# ─────────────────────────────────────────────

class EmbeddingExtractor:
    """Uses ArcFace (via DeepFace) to produce 512-d facial embeddings."""

    EMBEDDING_DIM = 512

    def __init__(self, model_name: str = "ArcFace"):
        self.model_name = model_name
        from deepface import DeepFace
        self._df = DeepFace
        logger.info(f"EmbeddingExtractor: DeepFace/{model_name} loaded.")

    def extract(self, face_img: np.ndarray) -> np.ndarray:
        """Returns L2-normalised 512-d numpy vector."""
        result = self._df.represent(
            img_path=face_img,
            model_name=self.model_name,
            enforce_detection=False,
            detector_backend="skip"
        )
        vec = np.array(result[0]["embedding"], dtype=np.float32)
        return self._l2_normalize(vec)

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec)
        return vec / (norm + 1e-10)


# ─────────────────────────────────────────────
# 4. FAISS Index Manager
# ─────────────────────────────────────────────

class FAISSIndexManager:
    """
    Builds and queries a FAISS flat-IP index for facial embeddings.
    Uses cosine similarity (via L2-normalised vectors + inner product).
    Falls back to brute-force numpy search when faiss-cpu is absent.
    """

    def __init__(self, dim: int = 512, index_path: str = "models/face_index.faiss",
                 meta_path: str = "models/face_meta.json"):
        self.dim = dim
        self.index_path = index_path
        self.meta_path = meta_path
        self._index = None
        self._metadata: list[dict] = []   # [{image_path, label, ...}, ...]
        self._embeddings: list[np.ndarray] = []   # fallback store
        self._backend = None

        try:
            import faiss
            self._faiss = faiss
            self._index = faiss.IndexFlatIP(dim)
            self._backend = "faiss"
            logger.info("FAISSIndexManager: faiss-cpu backend loaded.")
        except ImportError:
            logger.warning("faiss not available. Using numpy brute-force fallback.")
            self._backend = "numpy"

    def add(self, embedding: np.ndarray, meta: dict):
        """Add a single embedding + metadata to the index."""
        vec = embedding.reshape(1, -1).astype(np.float32)
        if self._backend == "faiss":
            self._index.add(vec)
        else:
            self._embeddings.append(embedding.copy())
        self._metadata.append(meta)

    def build_from_directory(self, image_dir: str,
                             detector: FaceDetector,
                             preprocessor: FacePreprocessor,
                             extractor: EmbeddingExtractor) -> int:
        """
        Crawls image_dir, detects faces, generates embeddings, populates index.
        Returns number of faces indexed.
        """
        image_dir = Path(image_dir)
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        indexed = 0

        for img_path in sorted(image_dir.rglob("*")):
            if img_path.suffix.lower() not in exts:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            faces = detector.detect(img)
            for i, face in enumerate(faces):
                preprocessed = preprocessor.preprocess(face["face_crop"])
                embedding = extractor.extract(preprocessed)

                self.add(
                    embedding,
                    {
                        "image_path": str(img_path).replace("\\", "/"),
                        "face_index": i,
                        "label": img_path.parent.name,
                        "bbox": face["bbox"],
                        "detection_conf": face["confidence"]
                    }
                )
                indexed += 1
        logger.info(f"Indexed {indexed} faces from {image_dir}")
        return indexed

    def save(self):
        """Saves index and metadata to disk."""
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.meta_path), exist_ok=True)

        if self._backend == "faiss":
            self._faiss.write_index(self._index, self.index_path)
        else:
            np.save(self.index_path + ".npy", np.array(self._embeddings, dtype=np.float32))

        # Convert numpy types to native Python types for JSON serialization
        def _to_native(obj):
            if isinstance(obj, dict):
                return {k: _to_native(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_to_native(v) for v in obj]
            if hasattr(obj, 'item'):   # numpy scalar
                return obj.item()
            return obj

        with open(self.meta_path, 'w') as f:
            json.dump([_to_native(m) for m in self._metadata], f, indent=4)
        logger.info(f"Index and metadata saved successfully: {self.index_path}")

    def load(self):
        """Loads index and metadata from disk."""
        if not os.path.exists(self.meta_path):
            raise FileNotFoundError("Index not found. Run build_from_directory() first.")
        with open(self.meta_path) as f:
            self._metadata = json.load(f)

        if self._backend == "faiss" and os.path.exists(self.index_path):
            self._index = self._faiss.read_index(self.index_path)
        elif os.path.exists(self.index_path + ".npy"):
            self._embeddings = list(np.load(self.index_path + ".npy"))
        else:
            raise FileNotFoundError(f"Weights/Npy index file not found: {self.index_path}")
        logger.info(f"Index loaded: {len(self._metadata)} faces.")

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict]:
        """
        Returns top_k results sorted by similarity (desc).
        Each result: {rank, similarity, image_path, label, bbox, ...}
        """
        if len(self._metadata) == 0:
            return []

        query = query_embedding.reshape(1, -1).astype(np.float32)
        k = min(top_k, len(self._metadata))

        if self._backend == "faiss":
            scores, indices = self._index.search(query, k)
            scores, indices = scores[0], indices[0]
        else:
            db = np.array(self._embeddings, dtype=np.float32)
            scores_all = (db @ query[0]).flatten()
            indices = np.argsort(-scores_all)[:k]
            scores = scores_all[indices]

        results = []
        for rank, (idx, score) in enumerate(zip(indices, scores), 1):
            if idx < 0 or idx >= len(self._metadata):
                continue
            entry = dict(self._metadata[idx])
            entry["rank"] = rank
            entry["similarity"] = float(score)
            results.append(entry)
        return results

    @property
    def size(self) -> int:
        return len(self._metadata)


# ─────────────────────────────────────────────
# 5. FaceSeek Pipeline (Orchestrator)
# ─────────────────────────────────────────────

class FaceSeekPipeline:
    """
    End-to-end orchestrator. Usage:
        pipeline = FaceSeekPipeline()
        pipeline.build_index("path/to/images/")
        results  = pipeline.search("query.jpg", top_k=5)
    """

    def __init__(self, index_path: str = "models/face_index.faiss",
                 meta_path: str  = "models/face_meta.json",
                 detector_model_path: str = "models/yolov8n-face.pt"):
        self.detector    = FaceDetector(model_path=detector_model_path)
        self.preprocessor = FacePreprocessor()
        self.extractor   = EmbeddingExtractor()
        self.index_mgr   = FAISSIndexManager(
            dim=EmbeddingExtractor.EMBEDDING_DIM,
            index_path=index_path,
            meta_path=meta_path
        )
        self._index_built = False

    def build_index(self, image_dir: str) -> int:
        n = self.index_mgr.build_from_directory(
            image_dir, self.detector, self.preprocessor, self.extractor
        )
        self.index_mgr.save()
        self._index_built = True
        return n

    def load_index(self):
        self.index_mgr.load()
        self._index_built = True

    def search(self, image_input, top_k: int = 5) -> dict:
        """
        Args:
            image_input: file path (str/Path) OR numpy BGR array
        Returns:
            {success, query_faces_detected, results: [...], elapsed_ms}
        """
        t0 = time.perf_counter()

        # Load image
        if isinstance(image_input, (str, Path)):
            img = cv2.imread(str(image_input))
            if img is None:
                return {"success": False, "error": f"Cannot read: {image_input}"}
        else:
            img = image_input

        # Detect faces in query
        t_detect_start = time.perf_counter()
        faces = self.detector.detect(img)
        t_detect = (time.perf_counter() - t_detect_start) * 1000

        if not faces:
            return {
                "success": False, 
                "error": "No face detected in query image.",
                "query_faces_detected": 0,
                "detection_time_ms": round(t_detect, 2),
                "elapsed_ms": (time.perf_counter() - t0) * 1000
            }

        # Use highest-confidence face
        query_face = max(faces, key=lambda f: f["confidence"])
        preprocessed = self.preprocessor.preprocess(query_face["face_crop"])
        query_emb    = self.extractor.extract(preprocessed)

        t_search_start = time.perf_counter()
        results = self.index_mgr.search(query_emb, top_k)
        
        # Scale similarity to intuitive user-friendly percentages
        for r in results:
            raw_sim = r["similarity"]
            if raw_sim <= 0.0:
                scaled_sim = 0.0
            elif raw_sim >= 1.0:
                scaled_sim = 1.0
            elif raw_sim < 0.30:
                scaled_sim = (raw_sim / 0.30) * 0.90
            else:
                scaled_sim = 0.90 + (raw_sim - 0.30) / 0.70 * 0.09
            r["similarity"] = scaled_sim

        t_search = (time.perf_counter() - t_search_start) * 1000

        elapsed = (time.perf_counter() - t0) * 1000

        return {
            "success": True,
            "query_faces_detected": len(faces),
            "query_bbox": query_face["bbox"],
            "query_confidence": query_face["confidence"],
            "results": results,
            "detection_time_ms": round(t_detect, 2),
            "search_time_ms": round(t_search, 2),
            "elapsed_ms": round(elapsed, 2),
            "index_size": self.index_mgr.size
        }

    def search_from_bytes(self, img_bytes: bytes, top_k: int = 5) -> dict:
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return self.search(img, top_k)


# ─────────────────────────────────────────────
# 6. Evaluation Utilities
# ─────────────────────────────────────────────

class Evaluator:
    """Computes Accuracy, Precision, Recall, F1, mAP, and Response Time."""

    @staticmethod
    def compute_metrics(results_list: list[dict], ground_truth: list[str]) -> dict:
        """
        results_list: list of search() outputs
        ground_truth: list of true label for each query
        """
        tp = fp = fn = tn = 0
        ap_list = []

        for result, true_label in zip(results_list, ground_truth):
            if not result.get("success"):
                fn += 1
                continue
            retrieved_labels = [r["label"] for r in result["results"]]
            # Binary: relevant = any match with true_label
            relevant = [1 if l.lower() == true_label.lower() else 0 for l in retrieved_labels]
            # TP/FP/FN for top-1
            if retrieved_labels and retrieved_labels[0].lower() == true_label.lower():
                tp += 1
            elif retrieved_labels:
                fp += 1
            if true_label not in retrieved_labels:
                fn += 1
            # Average Precision
            prec_at_k = []
            hits = 0
            for k, rel in enumerate(relevant, 1):
                if rel:
                    hits += 1
                    prec_at_k.append(hits / k)
            ap_list.append(np.mean(prec_at_k) if prec_at_k else 0.0)

        total = len(results_list)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0
        accuracy  = tp / total if total > 0 else 0
        mAP       = np.mean(ap_list) if ap_list else 0

        return {
            "accuracy":  round(accuracy,  4),
            "precision": round(precision, 4),
            "recall":    round(recall,    4),
            "f1_score":  round(f1,        4),
            "mAP":       round(mAP,       4),
        }

    @staticmethod
    def benchmark_response_time(pipeline: FaceSeekPipeline,
                                 image_paths: list[str], top_k: int = 5) -> dict:
        times = []
        for path in image_paths:
            result = pipeline.search(path, top_k=top_k)
            if result.get("success"):
                times.append(result["elapsed_ms"])
        return {
            "n_queries":  len(times),
            "mean_ms":    round(np.mean(times), 2) if times else 0,
            "std_ms":     round(np.std(times),  2) if times else 0,
            "min_ms":     round(np.min(times),  2) if times else 0,
            "max_ms":     round(np.max(times),  2) if times else 0,
        }
