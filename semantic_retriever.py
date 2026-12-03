from pathlib import Path
import json
import time
import hashlib

import numpy as np
from tqdm import tqdm
from fastembed import TextEmbedding


# ================= CONFIGURATION =================

ROOT = Path(__file__).resolve().parent

CORPUS_PATH = ROOT / "processed" / "corpus.jsonl"

INDEX_DIR = ROOT / "indexes"

INDEX_DIR.mkdir(exist_ok=True)

EMBEDDING_PATH = INDEX_DIR / "embeddings.npy"

METADATA_PATH = INDEX_DIR / "embedding_metadata.json"

MODEL_NAME = "BAAI/bge-small-en-v1.5"

BATCH_SIZE = 64

THREADS = 6


# ================= SEMANTIC RETRIEVER =================

class SemanticRetriever:

    def __init__(self):

        start = time.perf_counter()

        print("Loading corpus...")

        self.records = []

        with open(CORPUS_PATH, encoding="utf-8") as f:

            for line in f:

                if line.strip():
                    self.records.append(json.loads(line))

        print("Records loaded:", len(self.records))

        self.corpus_hash = hashlib.sha256(
            CORPUS_PATH.read_bytes()
        ).hexdigest()

        print("Loading embedding model...")

        self.model = TextEmbedding(
            model_name=MODEL_NAME,
            threads=THREADS
        )

        print("Embedding model loaded.")

        if self.valid_index():

            print("Loading saved embeddings...")

            self.embeddings = np.load(
                EMBEDDING_PATH,
                allow_pickle=False
            )

        else:

            self.build_index()

        print("Embedding shape:", self.embeddings.shape)

        print(
            f"Semantic index ready in "
            f"{time.perf_counter() - start:.2f} seconds"
        )


    # ================= INDEX VALIDATION =================

    def valid_index(self):

        if not EMBEDDING_PATH.exists():
            return False

        if not METADATA_PATH.exists():
            return False

        try:

            metadata = json.loads(
                METADATA_PATH.read_text(encoding="utf-8")
            )

            if metadata["model"] != MODEL_NAME:
                return False

            if metadata["corpus_hash"] != self.corpus_hash:
                return False

            if metadata["record_count"] != len(self.records):
                return False

            vectors = np.load(
                EMBEDDING_PATH,
                mmap_mode="r",
                allow_pickle=False
            )

            return vectors.shape == (
                len(self.records), 384
            )

        except Exception:
            return False


    # ================= BUILD INDEX =================

    def build_index(self):

        print("\nGenerating corpus embeddings...")
        print("Total records:", len(self.records))

        start = time.perf_counter()

        texts = [
            record["text"]
            for record in self.records
        ]

        vectors = np.empty(
            (len(texts), 384),
            dtype=np.float32
        )

        generator = self.model.embed(
            texts,
            batch_size=BATCH_SIZE
        )

        for i, vector in enumerate(
            tqdm(
                generator,
                total=len(texts),
                desc="Generating embeddings",
                unit="records"
            )
        ):

            vectors[i] = vector

        # Normalize for cosine similarity

        norms = np.linalg.norm(
            vectors,
            axis=1,
            keepdims=True
        )

        vectors /= np.maximum(norms, 1e-12)

        self.embeddings = vectors

        print("\nSaving embeddings...")

        temp_path = INDEX_DIR / "embeddings_temp.npy"

        np.save(temp_path, self.embeddings)

        temp_path.replace(EMBEDDING_PATH)

        metadata = {
            "model": MODEL_NAME,
            "record_count": len(self.records),
            "dimensions": 384,
            "corpus_hash": self.corpus_hash
        }

        METADATA_PATH.write_text(
            json.dumps(metadata, indent=4),
            encoding="utf-8"
        )

        print("Embeddings saved successfully.")

        print(
            f"Index size: "
            f"{EMBEDDING_PATH.stat().st_size / 1024**2:.2f} MB"
        )

        print(
            f"Total embedding time: "
            f"{time.perf_counter() - start:.2f} seconds"
        )


    # ================= SEMANTIC SEARCH =================

    def search(self, query, top_k=10, source=None):

        if not query.strip():
            return []

        query_vector = np.asarray(
            next(iter(self.model.query_embed(query))),
            dtype=np.float32
        )

        query_vector /= max(
            np.linalg.norm(query_vector),
            1e-12
        )

        # Cosine similarity

        scores = self.embeddings @ query_vector

        ranked_indices = np.argsort(-scores)

        results = []

        for index in ranked_indices:

            record = self.records[int(index)]

            if source is not None:

                if record["source"] != source:
                    continue

            results.append({
                "id": record["id"],
                "score": float(scores[index]),
                "source": record["source"],
                "citation": record["citation"],
                "text": record["text"],
                "metadata": record["metadata"]
            })

            if len(results) >= top_k:
                break

        return results


    # ================= DISPLAY RESULTS =================

    def display_results(self, results):

        print("\n" + "=" * 70)
        print("SEMANTIC SEARCH RESULTS")
        print("=" * 70)

        for rank, result in enumerate(results, start=1):

            print(f"\nRank: {rank}")

            print(f"Score: {result['score']:.4f}")

            print(f"Source: {result['source']}")

            print(f"Citation: {result['citation']}")

            print(f"Content: {result['text'][:1500]}")

            print("-" * 70)


# ================= MAIN =================

if __name__ == "__main__":

    print("=" * 70)
    print("RAG QUEST - SEMANTIC RETRIEVAL ENGINE")
    print("=" * 70)

    retriever = SemanticRetriever()

    while True:

        query = input(
            "\nEnter your question (or exit): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        start = time.perf_counter()

        results = retriever.search(
            query,
            top_k=10
        )

        elapsed = time.perf_counter() - start

        retriever.display_results(results)

        print(f"\nSearch time: {elapsed:.4f} seconds")