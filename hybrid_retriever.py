import time
from collections import defaultdict, Counter

from retriever import Retriever
from semantic_retriever import SemanticRetriever


# ================= CONFIGURATION =================

RRF_K = 60

BM25_TOP_K = 50

SEMANTIC_TOP_K = 50

FINAL_TOP_K = 20


# ================= HYBRID RETRIEVER =================

class HybridRetriever:

    def __init__(self):

        start = time.perf_counter()

        print("\nInitializing BM25 retriever...")

        self.bm25 = Retriever()

        print("\nInitializing semantic retriever...")

        self.semantic = SemanticRetriever()

        print(
            f"\nHybrid retriever ready in "
            f"{time.perf_counter() - start:.2f} seconds"
        )


    # ================= RRF FUSION =================

    def reciprocal_rank_fusion(
        self,
        ranked_lists,
        weights=None
    ):

        scores = defaultdict(float)

        records = {}

        ranking_details = defaultdict(dict)

        if weights is None:
            weights = [1.0] * len(ranked_lists)

        for list_index, ranked_list in enumerate(
            ranked_lists
        ):

            weight = weights[list_index]

            for rank, result in enumerate(
                ranked_list, start=1
            ):

                record_id = result["id"]

                scores[record_id] += (
                    weight / (RRF_K + rank)
                )

                records[record_id] = result.copy()

                ranking_details[record_id][
                    list_index
                ] = rank

        ranked_ids = sorted(
            scores,
            key=scores.get,
            reverse=True
        )

        fused_results = []

        for record_id in ranked_ids:

            record = records[record_id]

            record["rrf_score"] = scores[record_id]

            record["rank_details"] = (
                ranking_details[record_id]
            )

            fused_results.append(record)

        return fused_results


    # ================= SOURCE DIVERSITY =================

    def diversify(self, results, top_k):

        selected = []

        source_counts = Counter()

        selected_ids = set()

        limits = {
            "document": 6,
            "email": 6,
            "slack": 6,
            "sql": 6,
            "log": 5,
            "email_attachment": 2
        }

        for result in results:

            source = result["source"]

            limit = limits.get(source, 4)

            if source_counts[source] >= limit:
                continue

            selected.append(result)

            selected_ids.add(result["id"])

            source_counts[source] += 1

            if len(selected) >= top_k:
                return selected

        # Fill remaining positions if needed

        for result in results:

            if result["id"] in selected_ids:
                continue

            selected.append(result)

            selected_ids.add(result["id"])

            if len(selected) >= top_k:
                break

        return selected


    # ================= HYBRID SEARCH =================

    def search(
        self,
        query,
        top_k=FINAL_TOP_K,
        source=None
    ):

        if not query.strip() or top_k <= 0:
            return []

        # Keyword retrieval

        bm25_results = self.bm25.search(
            query,
            top_k=BM25_TOP_K,
            source=source
        )

        # Semantic retrieval

        semantic_results = self.semantic.search(
            query,
            top_k=SEMANTIC_TOP_K,
            source=source
        )

        # Combine both rankings

        fused = self.reciprocal_rank_fusion(
            [
                bm25_results,
                semantic_results
            ],
            weights=[1.0, 1.0]
        )

        # Prevent one source from dominating

        if source is None:

            return self.diversify(
                fused,
                top_k
            )

        return fused[:top_k]


    # ================= DISPLAY RESULTS =================

    def display_results(self, results):

        print("\n" + "=" * 70)

        print("HYBRID SEARCH RESULTS")

        print("=" * 70)

        for rank, result in enumerate(
            results, start=1
        ):

            details = result["rank_details"]

            print(f"\nRank: {rank}")

            print(
                f"RRF Score: "
                f"{result['rrf_score']:.6f}"
            )

            print(
                f"BM25 Rank: "
                f"{details.get(0, 'Not found')}"
            )

            print(
                f"Semantic Rank: "
                f"{details.get(1, 'Not found')}"
            )

            print(
                f"Source: {result['source']}"
            )

            print(
                f"Citation: {result['citation']}"
            )

            print(
                f"Content: "
                f"{result['text'][:1200]}"
            )

            print("-" * 70)

        counts = Counter(
            result["source"]
            for result in results
        )

        print("\nSource distribution:")

        for source, count in counts.items():
            print(f"  {source}: {count}")


# ================= MAIN =================

if __name__ == "__main__":

    print("=" * 70)

    print("RAG QUEST - HYBRID RETRIEVAL ENGINE")

    print("=" * 70)

    retriever = HybridRetriever()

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
            top_k=20
        )

        elapsed = time.perf_counter() - start

        retriever.display_results(results)

        print(f"\nSearch time: {elapsed:.4f} seconds")