from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from datetime import date
from pathlib import Path


DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class Edition:
    edition_id: str
    valid_from: date
    valid_to: date | None
    source_file: str
    source: str = "E-TAR"

    @classmethod
    def from_dict(cls, value: dict) -> "Edition":
        required = {"edition_id", "valid_from", "source_file"}
        missing = required - value.keys()
        if missing:
            raise ValueError(f"Edition entry is missing fields: {', '.join(sorted(missing))}")
        edition_id = str(value["edition_id"]).strip()
        if not edition_id or not re.fullmatch(r"[A-Za-z0-9._-]+", edition_id):
            raise ValueError(f"Invalid edition_id: {edition_id!r}")
        valid_from = parse_iso_date(str(value["valid_from"]))
        valid_to = parse_iso_date(str(value["valid_to"])) if value.get("valid_to") else None
        if valid_to and valid_to < valid_from:
            raise ValueError(f"Edition {edition_id}: valid_to precedes valid_from.")
        source_file = str(value["source_file"]).strip()
        if not source_file or Path(source_file).name != source_file:
            raise ValueError("source_file must be a filename, not a path.")
        if Path(source_file).suffix.lower() != ".pdf":
            raise ValueError(f"source_file must be a PDF filename: {source_file!r}")
        return cls(edition_id, valid_from, valid_to, source_file, str(value.get("source", "E-TAR")))

    def to_dict(self) -> dict:
        return {
            "edition_id": self.edition_id,
            "valid_from": self.valid_from.isoformat(),
            "valid_to": self.valid_to.isoformat() if self.valid_to else None,
            "source_file": self.source_file,
            "source": self.source,
        }

    def covers(self, as_of: date) -> bool:
        return self.valid_from <= as_of and (self.valid_to is None or as_of <= self.valid_to)


def parse_iso_date(value: str) -> date:
    if not DATE_RE.fullmatch(value):
        raise ValueError(f"Date must use YYYY-MM-DD format, got {value!r}.")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date: {value!r}.") from exc


def load_editions(registry_path: Path) -> list[Edition]:
    if not registry_path.exists():
        return []
    try:
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid edition registry JSON: {registry_path}") from exc
    if not isinstance(raw, list):
        raise ValueError("Edition registry must contain a JSON array.")
    editions = [Edition.from_dict(item) for item in raw]
    ids = [edition.edition_id for edition in editions]
    if len(ids) != len(set(ids)):
        raise ValueError("Edition registry contains duplicate edition_id values.")
    filenames = [edition.source_file for edition in editions]
    if len(filenames) != len(set(filenames)):
        raise ValueError("Edition registry contains duplicate source_file values.")
    ordered = sorted(editions, key=lambda item: item.valid_from)
    for previous, current in zip(ordered, ordered[1:]):
        if previous.valid_to is None or current.valid_from <= previous.valid_to:
            raise ValueError(
                f"Overlapping edition validity periods: {previous.edition_id} and {current.edition_id}. "
                "Correct the registry using the official E-TAR validity dates."
            )
    return ordered


def save_editions(registry_path: Path, editions: list[Edition]) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps([edition.to_dict() for edition in sorted(editions, key=lambda x: x.valid_from)],
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    load_editions(registry_path)


def resolve_edition(registry_path: Path, as_of: str) -> Edition:
    requested_date = parse_iso_date(as_of)
    matches = [edition for edition in load_editions(registry_path) if edition.covers(requested_date)]
    if not matches:
        raise ValueError(
            f"No Labour Code edition is registered as valid on {requested_date.isoformat()}. "
            "Check data/editions.json and add the corresponding official consolidated PDF."
        )
    if len(matches) > 1:
        raise ValueError(f"More than one edition covers {requested_date.isoformat()}; fix the registry.")
    return matches[0]


def register_edition(
    registry_path: Path,
    raw_editions_dir: Path,
    edition_id: str,
    valid_from: str,
    valid_to: str | None,
    pdf_path: Path,
    source: str = "E-TAR",
) -> Edition:
    """Register a new edition and store its PDF directly in data/raw/editions/."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    existing = load_editions(registry_path)
    if any(item.edition_id == edition_id for item in existing):
        raise ValueError(f"Edition {edition_id!r} already exists in the registry.")
    target_dir = raw_editions_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    target_pdf = target_dir / pdf_path.name
    if pdf_path.resolve() != target_pdf.resolve():
        shutil.copy2(pdf_path, target_pdf)
    edition = Edition.from_dict({
        "edition_id": edition_id,
        "valid_from": valid_from,
        "valid_to": valid_to,
        "source_file": pdf_path.name,
        "source": source,
    })
    save_editions(registry_path, existing + [edition])
    return edition


def edition_pdf_path(raw_editions_dir: Path, edition: Edition) -> Path:
    """Resolve flat current layout; retain compatibility with the earlier nested layout."""
    flat_path = raw_editions_dir / edition.source_file
    if flat_path.exists():
        return flat_path
    legacy_nested_path = raw_editions_dir / edition.edition_id / edition.source_file
    return legacy_nested_path if legacy_nested_path.exists() else flat_path
