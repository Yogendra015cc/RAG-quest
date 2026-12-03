from pathlib import Path
import sqlite3
import json
import re


# ================= CONFIGURATION =================

ROOT = Path(__file__).resolve().parent

DB_PATH = (
    ROOT / "dataset" / "database" / "mwi_enterprise.db"
)


# ================= ENTITY IDENTIFICATION =================

ENTITY_TABLES = {
    "EMP": ("employees", "emp_id"),
    "CR": ("creators", "creator_id"),
    "PAY": ("payouts", "payout_id"),
    "AG": ("agencies", "agency_id"),
    "PRJ": ("projects", "project_id"),
    "INC": ("incidents", "incident_id")
}


ENTITY_PATTERN = re.compile(
    r"\b(?:INC-\d{4}-\d+|"
    r"(?:EMP|CR|PAY|AG|PRJ)-\d+)\b",
    re.IGNORECASE
)


# ================= SQL ENGINE =================

class SQLEngine:

    def __init__(self):

        self.conn = sqlite3.connect(
            DB_PATH.resolve().as_uri() + "?mode=ro",
            uri=True
        )

        self.conn.row_factory = sqlite3.Row

        self.conn.execute("PRAGMA query_only = ON")

        print("SQL engine initialized successfully.")


    # ================= EXECUTE QUERY =================

    def query(self, sql, params=()):

        cursor = self.conn.execute(sql, params)

        return [
            dict(row)
            for row in cursor.fetchall()
        ]


    # ================= EXTRACT ENTITY IDs =================

    def extract_entities(self, text):

        entities = ENTITY_PATTERN.findall(text)

        return list(
            dict.fromkeys(
                entity.upper()
                for entity in entities
            )
        )


    # ================= FORMAT SQL RECORD =================

    def format_record(self, table, primary_key, row):

        text = " | ".join(
            f"{key}: {value}"
            for key, value in row.items()
            if value is not None
        )

        return {
            "id": f"SQL-{table}-{primary_key}",
            "source": "sql",
            "citation": f"[SQL: {table}:{primary_key}]",
            "text": f"Table: {table} | {text}",
            "metadata": {
                "table": table,
                "primary_key": primary_key,
                "row": row
            }
        }


    # ================= ENTITY LOOKUP =================

    def lookup_entity(self, entity_id):

        entity_id = entity_id.upper()

        prefix = entity_id.split("-")[0]

        if prefix not in ENTITY_TABLES:
            return []

        table, primary_key = ENTITY_TABLES[prefix]

        rows = self.query(
            f"SELECT * FROM {table} "
            f"WHERE {primary_key} = ?",
            (entity_id,)
        )

        return [
            self.format_record(
                table,
                row[primary_key],
                row
            )
            for row in rows
        ]


    # ================= PAYOUT RELATIONSHIPS =================

    def payout_details(self, payout_id):

        results = []

        payouts = self.lookup_entity(payout_id)

        for payout in payouts:

            results.append(payout)

            row = payout["metadata"]["row"]

            creator_id = row.get("creator_id")

            approver = row.get("approved_by")

            if creator_id:

                results.extend(
                    self.lookup_entity(creator_id)
                )

            if approver:

                results.extend(
                    self.lookup_entity(approver)
                )

        return results


    # ================= CREATOR RELATIONSHIPS =================

    def creator_details(self, creator_id):

        results = self.lookup_entity(creator_id)

        related_tables = {
            "channel_status": "creator_id",
            "payouts": "payout_id",
            "fraud_overrides": "override_id",
            "dmca_strikes": "strike_id"
        }

        for table, primary_key in related_tables.items():

            rows = self.query(
                f"SELECT * FROM {table} "
                "WHERE creator_id = ? "
                f"ORDER BY {primary_key} LIMIT 20",
                (creator_id,)
            )

            for row in rows:

                results.append(
                    self.format_record(
                        table,
                        row[primary_key],
                        row
                    )
                )

        return results


    # ================= MULTI-HOP ENTITY LOOKUP =================

    def expand_entity(self, entity_id):

        prefix = entity_id.split("-")[0].upper()

        if prefix == "PAY":

            return self.payout_details(entity_id)

        elif prefix == "CR":

            return self.creator_details(entity_id)

        elif prefix == "INC":

            results = self.lookup_entity(entity_id)

            for result in results.copy():

                owner = result["metadata"]["row"].get(
                    "owner_id"
                )

                if owner:

                    results.extend(
                        self.lookup_entity(owner)
                    )

            return results

        else:

            return self.lookup_entity(entity_id)


    # ================= DISPLAY =================

    def display(self, results):

        print("\n" + "=" * 65)

        print("SQL EVIDENCE")

        print("=" * 65)

        if not results:

            print("No matching records found.")

            return

        seen = set()

        for record in results:

            citation = record["citation"]

            if citation in seen:
                continue

            seen.add(citation)

            print("\nCitation:", citation)

            print("Content:", record["text"])

            print("-" * 65)


    def close(self):

        self.conn.close()


# ================= MAIN =================

if __name__ == "__main__":

    engine = SQLEngine()

    while True:

        query = input(
            "\nEnter an entity ID (or exit): "
        ).strip()

        if query.lower() == "exit":
            break

        entities = engine.extract_entities(query)

        if not entities:

            print("No supported entity IDs detected.")

            continue

        print("Detected entities:", entities)

        results = []

        for entity in entities:

            results.extend(
                engine.expand_entity(entity)
            )

        engine.display(results)

    engine.close()