"""Load trusted local financial documents for RAG ingestion."""

import logging
from pathlib import Path

from langchain_core.documents import Document

logger = logging.getLogger(__name__)
SUPPORTED_SUFFIXES = {".txt", ".md"}


class DocumentLoadError(RuntimeError):
    """Raised when trusted knowledge documents cannot be loaded safely."""


def load_trusted_documents(directory: str | Path) -> list[Document]:
    """Load UTF-8 text and Markdown files with source metadata."""
    root = Path(directory).expanduser()
    if not root.exists():
        raise DocumentLoadError(f"Financial knowledge directory does not exist: {root}")

    documents: list[Document] = []
    errors: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue

        try:
            text = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as exc:
            errors.append(f"{path}: {type(exc).__name__}")
            continue
        if not text:
            continue

        source_name = path.as_posix()
        try:
            source_name = path.relative_to(root).as_posix()
        except ValueError:
            pass

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "title": path.stem.replace("-", " ").replace("_", " ").title(),
                    "source": source_name,
                    "source_path": str(path),
                    "document_type": "trusted_local",
                },
            )
        )

    if errors:
        logger.warning("Some financial documents could not be loaded: %s", errors)
    return documents
