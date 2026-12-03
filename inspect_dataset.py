from pathlib import Path
import sqlite3
import json
from pypdf import PdfReader
from collections import Counter

ROOT = Path("dataset")

print("=" * 60)
print("RAG QUEST - DATASET INSPECTION")
print("=" * 60)

# 1. Overall dataset statistics

files = [f for f in ROOT.rglob("*") if f.is_file()]
total_size = sum(f.stat().st_size for f in files)

print("\n========== DATASET OVERVIEW ==========")
print("Total files:", len(files))
print(f"Total size: {total_size / (1024**2):.2f} MB")

extensions = Counter(f.suffix.lower() for f in files)

for ext, count in extensions.items():
    print(f"{ext}: {count}")


# 2. SQLite database inspection

print("\n========== DATABASE ==========")

db_path = ROOT / "database" / "mwi_enterprise.db"

conn = sqlite3.connect(
    db_path.resolve().as_uri() + "?mode=ro",
    uri=True
)

cursor = conn.cursor()

tables = cursor.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
).fetchall()

print("Total tables:", len(tables))

for (table,) in tables:

    safe_table = '"' + table.replace('"', '""') + '"'

    count = cursor.execute(
        f"SELECT COUNT(*) FROM {safe_table}"
    ).fetchone()[0]

    columns = cursor.execute(
        f"PRAGMA table_info({safe_table})"
    ).fetchall()

    print(f"\nTable: {table}")
    print("Records:", count)
    print("Columns:", [col[1] for col in columns])
    print("Primary keys:", [col[1] for col in columns if col[5]])

conn.close()


# 3. JSON inspection

print("\n========== JSON FILES ==========")

for file in sorted(ROOT.rglob("*.json")):

    print(f"\nFile: {file.name}")

    try:
        with open(file, encoding="utf-8-sig") as f:
            data = json.load(f)

        print("Type:", type(data).__name__)
        print("Length:", len(data))

        if isinstance(data, list) and data:
            if isinstance(data[0], dict):
                print("Record keys:", list(data[0].keys()))

        elif isinstance(data, dict):
            print("Keys:", list(data.keys()))

    except Exception as e:
        print("Error:", e)


# 4. PDF inspection

print("\n========== PDF DOCUMENTS ==========")

total_pages = 0

for file in sorted(ROOT.rglob("*.pdf")):

    try:
        reader = PdfReader(file)
        pages = len(reader.pages)
        total_pages += pages
        print(f"{file.name}: {pages} pages")

    except Exception as e:
        print(f"{file.name}: Error - {e}")

print("\nTotal PDF pages:", total_pages)


# 5. Log inspection

print("\n========== LOG FILES ==========")

for file in sorted((ROOT / "logs").iterdir()):

    if file.is_file():
        with open(file, encoding="utf-8", errors="replace") as f:
            lines = sum(1 for _ in f)

        print(f"{file.name}: {lines} physical lines")


print("\n" + "=" * 60)
print("DATASET INSPECTION COMPLETE")
print("=" * 60)