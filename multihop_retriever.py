
import re
import time
from collections import defaultdict, Counter

from hybrid_retriever import HybridRetriever
from sql_engine import SQLEngine


# ================= CONFIGURATION =================

INITIAL_TOP_K = 25
MAX_ENTITIES = 12
MAX_FINAL_RECORDS = 40


# ================= MULTI-HOP RETRIEVER =================

class MultiHopRetriever:

    def __init__(self):

        print("\nInitializing Multi-Hop Retriever V2...")

        self.hybrid = HybridRetriever()
        self.sql = SQLEngine()

        print("Building entity index...")

        self.entity_index = defaultdict(list)

        self.build_entity_index()

        print("Multi-Hop Retriever V2 ready.")


    # ================= ENTITY INDEX =================

    def build_entity_index(self):

        for record in self.hybrid.bm25.records:

            entities = self.sql.extract_entities(
                record["text"]
            )

            for entity in entities:

                self.entity_index[entity].append(
                    record
                )

        print(
            "Indexed entities:",
            len(self.entity_index)
        )


    # ================= IMPROVED ENTITY RANKING =================

    def rank_entities(self, query, results):

        entity_scores = defaultdict(float)

        q = query.lower()

        priorities = {
            "PAY": 1.0,
            "CR": 1.0,
            "EMP": 1.0,
            "INC": 1.0,
            "PRJ": 1.0,
            "AG": 1.0
        }

        # Financial investigation

        if any(word in q for word in [
            "payout", "payment", "paid",
            "settlement", "disbursement",
            "kyc", "monetization"
        ]):

            priorities["PAY"] = 5.0
            priorities["CR"] = 3.5
            priorities["EMP"] = 0.7
            priorities["PRJ"] = 0.4
            priorities["AG"] = 0.6

        # Security investigation

        if any(word in q for word in [
            "breach", "exposure", "bucket",
            "security", "incident", "pii",
            "unauthorized"
        ]):

            priorities["INC"] = 5.0
            priorities["EMP"] = 1.2
            priorities["PRJ"] = 0.8
            priorities["CR"] = 0.5
            priorities["PAY"] = 0.4

        # Creator investigation

        if any(word in q for word in [
            "creator", "channel", "onboarding",
            "watch hours", "partner"
        ]):

            priorities["CR"] = max(
                priorities["CR"], 3.0
            )

        # Project investigation

        if any(word in q for word in [
            "project", "deployment",
            "release", "deadline"
        ]):

            priorities["PRJ"] = max(
                priorities["PRJ"], 2.5
            )

        # Entities explicitly mentioned in question

        for entity in self.sql.extract_entities(query):

            entity_scores[entity] += 100.0

        # Extract entities from retrieved evidence

        for rank, record in enumerate(
            results, start=1
        ):

            text = record["text"]
            source = record["source"]

            # Remove Slack sender metadata

            if source == "slack" and " | text: " in text:

                text = text.split(
                    " | text: ", 1
                )[1]

            # Focus on actual email body

            elif source == "email" and " | body: " in text:

                text = text.split(
                    " | body: ", 1
                )[1]

                text = re.split(
                    r"Best regards|Kind regards|Regards,",
                    text,
                    maxsplit=1,
                    flags=re.IGNORECASE
                )[0]

            entities = self.sql.extract_entities(text)

            weight = 1.0 / (rank + 2)

            source_weights = {
                "slack": 3.0,
                "email": 2.0,
                "document": 0.8,
                "sql": 0.3,
                "log": 1.2,
                "email_attachment": 1.5
            }

            weight *= source_weights.get(
                source, 1.0
            )

            for entity in entities:

                prefix = entity.split("-")[0]

                priority = priorities.get(
                    prefix, 1.0
                )

                entity_scores[entity] += (
                    weight * priority
                )

        ranked = sorted(
            entity_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return ranked[:MAX_ENTITIES]


    # ================= RELATED RECORDS =================

    def related_records(
        self,
        entity,
        query,
        limit=4
    ):

        candidates = self.entity_index.get(
            entity, []
        )

        query_words = set(
            re.findall(
                r"[a-z0-9]+",
                query.lower()
            )
        )

        ranked = []

        for record in candidates:

            if record["source"] == "sql":
                continue

            words = set(
                re.findall(
                    r"[a-z0-9]+",
                    record["text"].lower()
                )
            )

            score = len(
                query_words.intersection(words)
            )

            ranked.append(
                (score, record)
            )

        ranked.sort(
            key=lambda item: item[0],
            reverse=True
        )

        return [
            record
            for score, record in ranked[:limit]
        ]


    # ================= IMPROVED DEDUPLICATION =================

    def deduplicate(self, records):

        unique = {}

        for record in records:

            if record["source"] == "sql":

                key = record["citation"]

            else:

                key = (
                    record["citation"],
                    record["text"]
                )

            if key not in unique:

                unique[key] = record

        return list(unique.values())


    # ================= MAIN SEARCH =================

    def search(self, query):

        if not query.strip():
            return []

        start = time.perf_counter()

        # Stage 1: Hybrid retrieval

        print("\nStage 1: Hybrid retrieval...")

        initial_results = self.hybrid.search(
            query,
            top_k=INITIAL_TOP_K
        )

        print(
            "Initial records:",
            len(initial_results)
        )

        # Stage 2: Entity identification

        print("\nStage 2: Entity identification...")

        entities = self.rank_entities(
            query,
            initial_results
        )

        print("\nDetected entities:")

        for entity, score in entities:

            print(
                f"  {entity}: {score:.4f}"
            )

        # Stage 3: SQL expansion

        print("\nStage 3: SQL expansion...")

        sql_results = []

        for entity, score in entities:

            expanded = self.sql.expand_entity(
                entity
            )

            sql_results.extend(
                expanded[:8]
            )

        sql_results = self.deduplicate(
            sql_results
        )

        print(
            "SQL records retrieved:",
            len(sql_results)
        )

        # Stage 4: Related evidence search

        print("\nStage 4: Related evidence search...")

        related = []

        for entity, score in entities:

            related.extend(
                self.related_records(
                    entity,
                    query,
                    limit=4
                )
            )

        related = self.deduplicate(
            related
        )

        print(
            "Related records retrieved:",
            len(related)
        )

        # Stage 5: Improved evidence fusion

        print("\nStage 5: Evidence fusion...")

        combined = self.deduplicate(
            sql_results[:18]
            + initial_results[:15]
            + related
            + initial_results[15:]
            + sql_results[18:]
        )

        final_results = combined[
            :MAX_FINAL_RECORDS
        ]

        elapsed = time.perf_counter() - start

        print(
            "\nFinal evidence records:",
            len(final_results)
        )

        print(
            f"Total retrieval time: "
            f"{elapsed:.4f} seconds"
        )

        return final_results


    # ================= DISPLAY RESULTS =================

    def display(self, results):

        print("\n" + "=" * 70)

        print("MULTI-HOP RETRIEVAL RESULTS V2")

        print("=" * 70)

        if not results:

            print("No relevant evidence found.")
            return

        for index, record in enumerate(
            results, start=1
        ):

            print(f"\nEvidence {index}")

            print(
                "Source:",
                record["source"]
            )

            print(
                "Citation:",
                record["citation"]
            )

            print(
                "Content:",
                record["text"][:1200]
            )

            print("-" * 70)

        counts = Counter(
            record["source"]
            for record in results
        )

        print("\nSource distribution:")

        for source, count in counts.items():

            print(f"  {source}: {count}")


    # ================= CLOSE ENGINE =================

    def close(self):

        self.sql.close()


# ================= MAIN =================

if __name__ == "__main__":

    print("=" * 70)

    print("RAG QUEST - MULTI-HOP RETRIEVAL V2")

    print("=" * 70)

    retriever = MultiHopRetriever()

    try:

        while True:

            query = input(
                "\nEnter your question (or exit): "
            ).strip()

            if query.lower() == "exit":
                break

            if not query:
                continue

            results = retriever.search(query)

            retriever.display(results)

    except KeyboardInterrupt:

        print("\nProgram stopped.")

    finally:

        retriever.close()

        print("\nMulti-Hop Retriever closed.")
