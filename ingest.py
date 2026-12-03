from pathlib import Path
import json
import csv
import sqlite3
from collections import Counter

from pypdf import PdfReader
from docx import Document


# ================= CONFIGURATION =================

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
OUTPUT = ROOT / "processed"

OUTPUT.mkdir(exist_ok=True)

records = []
errors = []


# ================= COMMON FUNCTIONS =================

def normalize(text):
    return " ".join(str(text).split())


def add_record(source, text, citation, **metadata):

    text = normalize(text)

    if not text:
        return

    records.append({
        "id": f"REC-{len(records) + 1:07d}",
        "source": source,
        "text": text,
        "citation": citation,
        "metadata": metadata
    })


def record_to_text(data):
    return " | ".join(
        f"{key}: {value}"
        for key, value in data.items()
        if value is not None
    )


# ================= PDF DOCUMENTS =================

def ingest_pdfs():

    print("\nProcessing PDF documents...")

    for file in sorted(
        (DATASET / "documents").glob("*.pdf")
    ):

        try:
            reader = PdfReader(file)

            for page_number, page in enumerate(
                reader.pages, start=1
            ):

                text = page.extract_text() or ""

                if not text.strip():
                    errors.append(
                        f"Empty PDF page: {file.name}#{page_number}"
                    )

                add_record(
                    "document",
                    f"{file.stem}\n{text}" if text.strip() else "",
                    f"[DOC: {file.name}#p{page_number}]",
                    filename=file.name,
                    page=page_number
                )

            print(f"  OK: {file.name}")

        except Exception as e:
            errors.append(f"{file.name}: {e}")


# ================= WORD DOCUMENTS =================

def ingest_docx():

    print("\nProcessing Word documents...")

    for file in sorted(
        (DATASET / "documents").glob("*.docx")
    ):

        try:
            doc = Document(file)

            section = "Introduction"
            content = []

            def save_section():

                if content:
                    add_record(
                        "document",
                        f"{file.stem} | {section} | "
                        + "\n".join(content),
                        f"[DOC: {file.name}#{section}]",
                        filename=file.name,
                        section=section
                    )

            for paragraph in doc.paragraphs:

                text = paragraph.text.strip()

                if not text:
                    continue

                if paragraph.style.name.startswith("Heading"):

                    save_section()
                    content = []
                    section = text

                else:
                    content.append(text)

            save_section()

            # Extract tables separately

            for table_number, table in enumerate(
                doc.tables, start=1
            ):

                rows = []

                for row in table.rows:

                    rows.append(
                        " | ".join(
                            cell.text for cell in row.cells
                        )
                    )

                add_record(
                    "document",
                    f"{file.stem}\n" + "\n".join(rows),
                    f"[DOC: {file.name}#table{table_number}]",
                    filename=file.name,
                    table=table_number
                )

            print(f"  OK: {file.name}")

        except Exception as e:
            errors.append(f"{file.name}: {e}")


# ================= TEXT AND MARKDOWN =================

def ingest_text_documents():

    print("\nProcessing TXT and Markdown...")

    folder = DATASET / "documents"

    files = sorted(
        list(folder.glob("*.txt"))
        + list(folder.glob("*.md"))
    )

    for file in files:

        try:
            section = "Introduction"
            content = []

            def save_section():

                if content:
                    add_record(
                        "document",
                        f"{file.stem} | {section} | "
                        + "\n".join(content),
                        f"[DOC: {file.name}#{section}]",
                        filename=file.name,
                        section=section
                    )

            lines = file.read_text(
                encoding="utf-8-sig"
            ).splitlines()

            for line in lines:

                if line.startswith("#"):

                    save_section()
                    content = []
                    section = line.lstrip("#").strip()

                else:
                    content.append(line)

            save_section()

            print(f"  OK: {file.name}")

        except Exception as e:
            errors.append(f"{file.name}: {e}")


# ================= EMAILS =================

def ingest_emails():

    print("\nProcessing emails...")

    file = DATASET / "emails" / "emails.json"

    with open(file, encoding="utf-8-sig") as f:
        emails = json.load(f)

    for email in emails:

        email_id = email["email_id"]

        add_record(
            "email",
            record_to_text(email),
            f"[EMAIL: {email_id}]",
            email_id=email_id,
            thread_id=email.get("thread_id"),
            timestamp=email.get("timestamp_utc"),
            subject=email.get("subject")
        )

    print(f"  Emails processed: {len(emails)}")

    # Extract email attachments

    attachment_folder = DATASET / "emails" / "attachments"

    for attachment in sorted(
        attachment_folder.glob("*.txt")
    ):

        text = attachment.read_text(
            encoding="utf-8-sig"
        )

        # Match attachment with its parent email

        matched = [
            email for email in emails
            if attachment.name in str(
                email.get("attachments", [])
            )
        ]

        if not matched:
            errors.append(
                f"Unlinked attachment: {attachment.name}"
            )

        for email in matched:

            add_record(
                "email_attachment",
                f"Attachment: {attachment.name}\n{text}",
                f"[EMAIL: {email['email_id']}]",
                filename=attachment.name,
                email_id=email["email_id"]
            )


# ================= SLACK =================

def ingest_slack():

    print("\nProcessing Slack messages...")

    folder = DATASET / "slack"

    with open(
        folder / "users.json",
        encoding="utf-8-sig"
    ) as f:
        users = json.load(f)

    user_map = {
        user["user_id"]: user
        for user in users
    }

    with open(
        folder / "messages.json",
        encoding="utf-8-sig"
    ) as f:
        messages = json.load(f)

    for message in messages:

        user = user_map.get(
            message.get("user_id"), {}
        )

        text = (
            f"Sender: {user.get('name', '')} | "
            f"Role: {user.get('role', '')} | "
            f"{record_to_text(message)}"
        )

        add_record(
            "slack",
            text,
            f"[SLACK: {message['message_id']}]",
            message_id=message["message_id"],
            channel=message.get("channel_name"),
            thread=message.get("thread_ts"),
            timestamp=message.get("timestamp_utc")
        )

    print(f"  Slack messages: {len(messages)}")


# ================= SQLITE DATABASE =================

def ingest_database():

    print("\nProcessing SQLite database...")

    db_path = (
        DATASET / "database" / "mwi_enterprise.db"
    )

    conn = sqlite3.connect(
        db_path.resolve().as_uri() + "?mode=ro",
        uri=True
    )

    conn.row_factory = sqlite3.Row

    tables = conn.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type='table'"
    ).fetchall()

    for table_row in tables:

        table = table_row["name"]

        safe_table = (
            '"' + table.replace('"', '""') + '"'
        )

        columns = conn.execute(
            f"PRAGMA table_info({safe_table})"
        ).fetchall()

        primary_keys = [
            col["name"]
            for col in columns
            if col["pk"]
        ]

        rows = conn.execute(
            f"SELECT * FROM {safe_table}"
        ).fetchall()

        for row in rows:

            data = dict(row)

            pk = ":".join(
                str(data[key])
                for key in primary_keys
            )

            if not pk:
                errors.append(
                    f"Missing primary key: {table}"
                )
                continue

            add_record(
                "sql",
                f"Table: {table} | "
                + record_to_text(data),
                f"[SQL: {table}:{pk}]",
                table=table,
                primary_key=pk,
                row=data
            )

        print(f"  {table}: {len(rows)} rows")

    conn.close()


# ================= LOG FILES =================

def ingest_logs():

    print("\nProcessing logs...")

    folder = DATASET / "logs"

    for file in sorted(folder.iterdir()):

        if not file.is_file():
            continue

        count = 0

        try:

            # CSV files

            if file.suffix == ".csv":

                with open(
                    file,
                    encoding="utf-8-sig",
                    newline=""
                ) as f:

                    reader = csv.DictReader(f)

                    # Read header first
                    _ = reader.fieldnames

                    while True:

                        line_number = reader.line_num + 1

                        try:
                            row = next(reader)
                        except StopIteration:
                            break

                        add_record(
                            "log",
                            f"{file.stem} | "
                            + record_to_text(row),
                            f"[LOG: {file.name}:{line_number}]",
                            filename=file.name,
                            line=line_number
                        )

                        count += 1

            # JSON Lines and plain log files

            else:

                with open(
                    file,
                    encoding="utf-8-sig"
                ) as f:

                    for line_number, line in enumerate(
                        f, start=1
                    ):

                        line = line.strip()

                        if not line:
                            continue

                        text = line

                        if file.suffix == ".json":

                            try:
                                data = json.loads(line)

                                if isinstance(data, dict):
                                    text = record_to_text(data)

                            except json.JSONDecodeError:
                                errors.append(
                                    f"Invalid JSONL: "
                                    f"{file.name}:{line_number}"
                                )

                        add_record(
                            "log",
                            f"{file.stem} | {text}",
                            f"[LOG: {file.name}:{line_number}]",
                            filename=file.name,
                            line=line_number
                        )

                        count += 1

            print(f"  {file.name}: {count} records")

        except Exception as e:
            errors.append(f"{file.name}: {e}")


# ================= SAVE CORPUS =================

def save_corpus():

    output_file = OUTPUT / "corpus.jsonl"

    with open(
        output_file, "w", encoding="utf-8"
    ) as f:

        for record in records:

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    stats = Counter(
        record["source"]
        for record in records
    )

    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)

    for source, count in stats.items():
        print(f"{source}: {count}")

    print("\nTotal records:", len(records))

    print(
        f"Corpus size: "
        f"{output_file.stat().st_size / 1024**2:.2f} MB"
    )

    print("Errors:", len(errors))

    report = {
        "total_records": len(records),
        "source_counts": dict(stats),
        "errors": errors
    }

    with open(
        OUTPUT / "ingestion_report.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4,
            ensure_ascii=False
        )

    if errors:

        print("\nWarnings:")

        for error in errors[:20]:
            print("  ", error)

    print("\nSaved:", output_file)
    print("INGESTION COMPLETE")


# ================= MAIN =================

if __name__ == "__main__":

    print("=" * 60)
    print("RAG QUEST - DATA INGESTION ENGINE")
    print("=" * 60)

    ingest_pdfs()
    ingest_docx()
    ingest_text_documents()
    ingest_emails()
    ingest_slack()
    ingest_database()
    ingest_logs()

    save_corpus()