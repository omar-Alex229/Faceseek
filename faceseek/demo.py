"""
FaceSeek Demo Script
Builds a synthetic demo index and runs a sample search.
Run:  python demo.py
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from dataset  import DatasetManager
from pipeline import FaceSeekPipeline, Evaluator


def run_demo():
    print("\n" + "="*60)
    print("  FaceSeek — Demo Run")
    print("="*60)

    # 1. Create synthetic demo dataset
    dm = DatasetManager()
    demo_dir = dm.create_demo_dataset(n_identities=8, n_images=6)
    stats = dm.dataset_stats(demo_dir)
    print(f"\n[Dataset]  {stats}")

    # 2. Build FAISS index
    Path("models").mkdir(exist_ok=True)
    pipeline = FaceSeekPipeline(
        index_path="models/face_index.faiss",
        meta_path="models/face_meta.json"
    )
    n = pipeline.build_index(str(demo_dir))
    print(f"[Index]    {n} faces indexed.")

    # 3. Run sample search
    query_path = list((demo_dir / "person_000").glob("*.jpg"))[0]
    print(f"\n[Query]    {query_path}")
    result = pipeline.search(str(query_path), top_k=5)

    if result["success"]:
        print(f"[Result]   Response time: {result['elapsed_ms']} ms")
        print(f"           Index size:    {result['index_size']} faces")
        print(f"           Detected faces in query: {result['query_faces_detected']}")
        print("\n  Top-5 Matches:")
        for r in result["results"]:
            print(f"    Rank {r['rank']}: {r['label']:15s}  similarity={r['similarity']:.4f}")
    else:
        print(f"[Error]    {result.get('error')}")

    # 4. Benchmark
    from pathlib import Path as P
    query_paths = [str(p) for identity in demo_dir.iterdir() if identity.is_dir()
                   for p in list(identity.glob("*.jpg"))[:1]]
    bench = Evaluator.benchmark_response_time(pipeline, query_paths)
    print(f"\n[Benchmark] {bench}")

    print("\n" + "="*60)
    print("  Demo complete. Launch the web app with:")
    print("    cd src && python app.py")
    print("="*60 + "\n")


if __name__ == "__main__":
    run_demo()
