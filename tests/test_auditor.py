import json
from pathlib import Path
import pytest

from legallens.auditor import audit_directory, inspect_file, main

EXPECTED_REPORT_KEYS = {
    "generated_at",
    "input_directory",
    "audited_count",
    "error_count",
    "counts_by_extension",
    "files",
    "errors",
}

EXPECTED_FILE_KEYS = {
    "filename",
    "extension",
    "size_bytes",
    "unit_count",
    "unit_type",
    "audited_at",
}


def test_audit_directory_separates_valid_and_invalid_files(sample_legal_dir: Path):
    report = audit_directory(sample_legal_dir)

    assert set(report.keys()) == EXPECTED_REPORT_KEYS
    assert report["audited_count"] == 1
    assert report["error_count"] == 2
    assert report["counts_by_extension"] == {".txt": 1}

    valid_file = report["files"][0]
    assert set(valid_file.keys()) == EXPECTED_FILE_KEYS
    assert valid_file["filename"] == "termination_clause.txt"
    assert valid_file["unit_count"] == 2
    assert valid_file["unit_type"] == "lines"


@pytest.mark.parametrize(
    "filename,content,expected_lines",
    [
        ("a.txt", "line 1\nline 2\n", 2),
        ("b.csv", "clause,days\nnotice,30\nprobation,90\n", 3),
    ],
)
def test_inspect_file_counts_lines_for_text_and_csv(
    tmp_path: Path, filename: str, content: str, expected_lines: int
):
    target = tmp_path / filename
    target.write_text(content, encoding="utf-8")

    record = inspect_file(target)
    assert record.unit_count == expected_lines
    assert record.unit_type == "lines"


@pytest.mark.parametrize(
    "filename,data,expected_error",
    [
        ("zero.txt", b"", "File is empty (0 bytes)."),
        ("contract.docx", b"fake content", "Unsupported file extension: .docx"),
    ],
)
def test_inspect_file_raises_on_invalid_files(
    tmp_path: Path, filename: str, data: bytes, expected_error: str
):
    target = tmp_path / filename
    target.write_bytes(data)

    with pytest.raises(ValueError, match=expected_error.replace("(", r"\(").replace(")", r"\)")):
        inspect_file(target)


def test_cli_main_writes_valid_json_report_offline(
    sample_legal_dir: Path, tmp_path: Path, monkeypatch
):
    output_file = tmp_path / "reports" / "report.json"
    monkeypatch.setenv("ENV", "test")

    exit_code = main(["--input-dir", str(sample_legal_dir), "--output", str(output_file)])
    assert exit_code == 0
    assert output_file.exists()

    parsed = json.loads(output_file.read_text(encoding="utf-8"))
    assert set(parsed.keys()) == EXPECTED_REPORT_KEYS
    assert parsed["audited_count"] == 1
    assert parsed["error_count"] == 2