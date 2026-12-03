from pathlib import Path
import json
import re
import time

import numpy as np
from rank_bm25 import BM25Okapi


# ================= CONFIGURATION =================

ROOT = Path(__file__).resolve().parent

CORPUS_PATH = ROOT / "processed" / "corpus.jsonl"


# ================= TOKENIZATION =================

def tokenize(text):

    text = str(text).lower()

    tokens = re.findall(
        r"[a-z0-9]+",
        text
    )

    return tokens


# ================= RETRIEVAL ENGINE =================

class Retriever:

    def __init__(self):

        start = time.perf_counter()

        print("Loading knowledge base...")

        self.records = []

        with open(
            CORPUS_PATH,
            encoding="utf-8"
        ) as f:

            for line in f:

                if line.strip():
                    self.records.append(
                        json.loads(line)
                    )

        print("Records loaded:", len(self.records))

        print("Tokenizing corpus...")

        self.tokenized_corpus = [
            tokenize(record["text"])
            for record in self.records
        ]

        print("Building BM25 index...")

        self.bm25 = BM25Okapi(
            self.tokenized_corpus
        )

        elapsed = time.perf_counter() - start

        print(f"Index ready in {elapsed:.2f} seconds")


    # ================= SEARCH =================

    def search(self, query, top_k=10, source=None):

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(
            query_tokens
        )

        ranked_indices = np.argsort(-scores)

        results = []

        for index in ranked_indices:

            record = self.records[int(index)]

            if source is not None:

                if record["source"] != source:
                    continue

            if scores[index] <= 0:
                continue

            result = {
                "id": record["id"],
                "score": float(scores[index]),
                "source": record["source"],
                "citation": record["citation"],
                "text": record["text"],
                "metadata": record["metadata"]
            }

            results.append(result)

            if len(results) >= top_k:
                break

        return results


    # ================= DISPLAY RESULTS =================

    def display_results(self, results):

        if not results:

            print("No relevant records found.")
            return

        print("\n" + "=" * 70)
        print("SEARCH RESULTS")
        print("=" * 70)

        for rank, result in enumerate(
            results, start=1
        ):

            print(f"\nRank: {rank}")

            print(
                f"Score: {result['score']:.4f}"
            )

            print(
                f"Source: {result['source']}"
            )

            print(
                f"Citation: {result['citation']}"
            )

            print(
                f"Content: {result['text'][:1500]}"
            )

            print("-" * 70)


# ================= MAIN =================

if __name__ == "__main__":

    print("=" * 70)
    print("RAG QUEST - BM25 RETRIEVAL ENGINE")
    print("=" * 70)

    retriever = Retriever()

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

        print(
            f"\nSearch time: {elapsed:.4f} seconds"
        )