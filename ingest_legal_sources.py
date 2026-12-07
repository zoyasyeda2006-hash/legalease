import argparse
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

from database import SessionLocal
from rag import RetrievalIndexError, index_official_source


MAX_SOURCE_BYTES = 25 * 1024 * 1024


def read_source_pages(path: Path) -> list[tuple[str, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return [
            (f"Page {page_number}", page.extract_text() or "")
            for page_number, page in enumerate(reader.pages, start=1)
        ]
    if suffix == ".docx":
        document = DocxDocument(str(path))
        paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
        for table in document.tables:
            for row in table.rows:
                paragraphs.append(" | ".join(cell.text.strip() for cell in row.cells))
        return [(f"Section {index}", paragraph) for index, paragraph in enumerate(paragraphs, start=1)]
    if suffix in (".txt", ".text"):
        return [("Text", path.read_text(encoding="utf-8", errors="strict"))]
    raise ValueError("Use a PDF, DOCX, TXT, or TEXT legal source file.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index a locally downloaded Indian official legal source for grounded chat."
    )
    parser.add_argument("--file", required=True, type=Path, help="Local PDF, DOCX, or TXT downloaded from the cited official source")
    parser.add_argument("--title", required=True, help="Readable title of the Act, judgment, or official guidance")
    parser.add_argument("--source-url", required=True, help="HTTPS URL on an Indian government or NIC domain")
    parser.add_argument("--verified-on", required=True, help="Date you verified this file against the official source (YYYY-MM-DD)")
    parser.add_argument("--jurisdiction", default="India (central)", help="Jurisdiction, e.g. India (central) or Karnataka")
    args = parser.parse_args()

    source_path = args.file.resolve(strict=True)
    if source_path.stat().st_size > MAX_SOURCE_BYTES:
        parser.error("Source file exceeds the 25 MB ingestion limit.")

    pages = read_source_pages(source_path)
    db = SessionLocal()
    try:
        count = index_official_source(
            db,
            title=args.title,
            source_url=args.source_url,
            verified_on=args.verified_on,
            jurisdiction=args.jurisdiction,
            pages=pages,
        )
    except (RetrievalIndexError, OSError, ValueError) as exc:
        parser.error(str(exc))
    finally:
        db.close()
    print(f"Indexed {count} text chunks from {args.title}.")
    print("The source URL and verification date will be shown with citations.")


if __name__ == "__main__":
    main()
