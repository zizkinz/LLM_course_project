import json

import pytest

from darbo_rag.editions import Edition, load_editions, parse_iso_date, resolve_edition, save_editions


def test_parse_iso_date_rejects_non_iso_format():
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        parse_iso_date("01-11-2026")


def test_resolve_edition_selects_correct_validity_period(tmp_path):
    registry = tmp_path / "editions.json"
    save_editions(registry, [
        Edition.from_dict({"edition_id": "2025-01-01", "valid_from": "2025-01-01", "valid_to": "2025-12-31", "source_file": "2025.pdf"}),
        Edition.from_dict({"edition_id": "2026-01-01", "valid_from": "2026-01-01", "valid_to": None, "source_file": "2026.pdf"}),
    ])
    assert resolve_edition(registry, "2025-06-15").edition_id == "2025-01-01"
    assert resolve_edition(registry, "2026-12-16").edition_id == "2026-01-01"


def test_resolve_edition_errors_when_date_is_not_covered(tmp_path):
    registry = tmp_path / "editions.json"
    registry.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="No Labour Code edition"):
        resolve_edition(registry, "2026-01-01")


def test_load_editions_rejects_overlapping_periods(tmp_path):
    registry = tmp_path / "editions.json"
    registry.write_text(json.dumps([
        {"edition_id": "a", "valid_from": "2025-01-01", "valid_to": "2025-06-30", "source_file": "a.pdf"},
        {"edition_id": "b", "valid_from": "2025-06-30", "valid_to": None, "source_file": "b.pdf"},
    ]), encoding="utf-8")
    with pytest.raises(ValueError, match="Overlapping"):
        load_editions(registry)


def test_register_edition_copies_pdf_and_writes_registry(tmp_path):
    from darbo_rag.editions import register_edition, edition_pdf_path

    source_pdf = tmp_path / "source.pdf"
    source_pdf.write_bytes(b"test-pdf-placeholder")
    registry = tmp_path / "data" / "editions.json"
    raw_dir = tmp_path / "data" / "raw" / "editions"

    edition = register_edition(
        registry_path=registry,
        raw_editions_dir=raw_dir,
        edition_id="2026-11-01",
        valid_from="2026-11-01",
        valid_to="2026-12-31",
        pdf_path=source_pdf,
    )

    stored_pdf = edition_pdf_path(raw_dir, edition)
    assert stored_pdf.read_bytes() == b"test-pdf-placeholder"
    assert resolve_edition(registry, "2026-12-16").edition_id == "2026-11-01"


def test_preconfigured_ar_registry_contains_all_43_supplied_editions():
    from pathlib import Path
    from datetime import date, timedelta

    project_root = Path(__file__).resolve().parents[1]
    editions = load_editions(project_root / "data" / "editions.json")

    assert len(editions) == 43
    assert editions[0].edition_id == "2017-07-01"
    assert editions[-1].edition_id == "2027-09-01"
    assert editions[-1].valid_to is None

    for current, following in zip(editions, editions[1:]):
        assert current.valid_to == following.valid_from - timedelta(days=1)
        assert current.source_file == f"AR_{current.edition_id}.pdf"


def test_preconfigured_registry_resolves_single_day_editions():
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    registry = project_root / "data" / "editions.json"

    assert resolve_edition(registry, "2020-07-30").edition_id == "2020-07-30"
    assert resolve_edition(registry, "2020-07-31").edition_id == "2020-07-30"
    assert resolve_edition(registry, "2027-01-01").edition_id == "2027-01-01"
    assert resolve_edition(registry, "2027-01-02").edition_id == "2027-01-02"
    assert resolve_edition(registry, "2028-01-01").edition_id == "2027-09-01"


def test_edition_pdf_path_uses_flat_folder_layout(tmp_path):
    from darbo_rag.editions import edition_pdf_path

    raw_dir = tmp_path / "data" / "raw" / "editions"
    raw_dir.mkdir(parents=True)
    pdf = raw_dir / "AR_2026-11-01.pdf"
    pdf.write_bytes(b"test-pdf")
    edition = Edition.from_dict({
        "edition_id": "2026-11-01",
        "valid_from": "2026-11-01",
        "valid_to": "2026-12-31",
        "source_file": "AR_2026-11-01.pdf",
    })

    assert edition_pdf_path(raw_dir, edition) == pdf
