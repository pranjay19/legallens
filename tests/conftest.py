from pathlib import Path
import pytest


@pytest.fixture
def sample_legal_dir(tmp_path: Path) -> Path:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    (docs_dir / "termination_clause.txt").write_text(
        "Clause 1: 30 days written notice.\nClause 2: Severance terms.\n",
        encoding="utf-8",
    )
    (docs_dir / "empty_doc.txt").write_text("", encoding="utf-8")
    (docs_dir / "unsupported.docx").write_bytes(b"fake docx content")
    return docs_dir