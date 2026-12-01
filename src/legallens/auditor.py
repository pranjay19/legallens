import argparse
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from pypdf import PdfReader

SUPPORTED_EXTENSIONS: set[str] = {".txt", ".csv", ".pdf"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("legallens.auditor")

@dataclass(frozen=True)
class FileAuditRecord:
    filename: str
    extension: str
    size_bytes: int
    unit_count: int
    unit_type: str
    audited_at: str

def inspect_file(file_path: Path) -> FileAuditRecord:
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension: {ext}")

    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        raise ValueError("File is empty (0 bytes).")

    if ext in {".txt", ".csv"}:
        with file_path.open("r", encoding="utf-8", errors="replace") as f:
            unit_count = sum(1 for _ in f)
        unit_type = "lines"
    else:
        reader = PdfReader(str(file_path))
        if reader.is_encrypted:
            raise ValueError("PDF is encrypted and cannot be read.")
        unit_count = len(reader.pages)
        unit_type = "pages"

    return FileAuditRecord(
        filename=file_path.name,
        extension=ext,
        size_bytes=size_bytes,
        unit_count=unit_count,
        unit_type=unit_type,
        audited_at=datetime.now(timezone.utc).isoformat(),
    )

def audit_directory(input_dir: Path) -> dict:
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    records: list[dict] = []
    errors: list[dict] = []
    extension_counts: dict[str, int] = {}

    for item in sorted(input_dir.iterdir()):
        if item.is_dir() or item.name.startswith("."):
            continue

        ext = item.suffix.lower()
        try:
            record = inspect_file(item)
            records.append(asdict(record))
            extension_counts[ext] = extension_counts.get(ext, 0) + 1
            logger.info("Audited %s (%d %s)", item.name, record.unit_count, record.unit_type)
        except Exception as exc:
            logger.warning("Skipped %s: %s", item.name, exc)
            errors.append({"filename": item.name, "error": str(exc)})

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_directory": str(input_dir),
        "audited_count": len(records),
        "error_count": len(errors),
        "counts_by_extension": extension_counts,
        "files": records,
        "errors": errors,
    }

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit a folder of legal/policy files and write JSON.")
    parser.add_argument("--input-dir", required=True, help="Directory containing files to audit")
    parser.add_argument("--output", required=True, help="Path to output JSON report")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = audit_directory(Path(args.input_dir))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Wrote report to %s", output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())