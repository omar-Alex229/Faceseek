import sys
from pathlib import Path
from pipeline import FaceSeekPipeline

def main():
    query_path = "hanin_new_photo.jpg"
    if not Path(query_path).exists():
        print(f"Query image {query_path} not found.")
        return

    # Initialize pipeline
    print("Initializing pipeline...")
    pipeline = FaceSeekPipeline()
    
    # Try loading index, if it fails, build it first
    try:
        pipeline.load_index()
    except Exception:
        print("Index files not found on disk. Building FAISS index from 'data/'...")
        pipeline.build_index("data/")
        pipeline.load_index()

    # Search
    print(f"Searching for matches for query image: {query_path}...")
    res = pipeline.search(query_path, top_k=3)
    if not res.get("success"):
        print(f"Search failed: {res.get('error')}")
        return

    # Print output in the exact user-specified format
    print("\n" + "="*40)
    print(f"Detected Face: {res['query_faces_detected']}")
    
    if len(res['results']) > 0:
        top_match = res['results'][0]
        label = top_match['label'].capitalize()
        sim_pct = top_match['similarity'] * 100
        
        print("\nIdentity:")
        print(label)
        
        print("\nSimilarity:")
        print(f"{sim_pct:.1f}%")
        
        print("\nTop Matches:")
        for idx, match in enumerate(res['results'], 1):
            filename = match['image_path'].split('/')[-1]
            print(f"{idx}. {filename}")
    else:
        print("\nNo matches found.")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()
