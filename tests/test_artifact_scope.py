from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_artifact_excludes_section4_entrypoints() -> None:
    assert not (ROOT / "scripts" / "section4_rq_analysis.py").exists()
    assert not (ROOT / "scripts" / "section4_figures").exists()


def test_section5_input_generator_uses_section5_named_data_module() -> None:
    source = (ROOT / "scripts" / "prepare_section5_transfer_inputs.py").read_text(encoding="utf-8")

    assert "section4_rq_analysis" not in source
    assert "import section5_data" in source


def test_section5_data_module_excludes_rq_table_and_figure_code() -> None:
    source = (ROOT / "scripts" / "section5_data.py").read_text(encoding="utf-8")

    forbidden = [
        "section4-rq",
        "Section 4",
        "RQ1",
        "RQ2",
        "RQ3",
        "write_",
        "ks_summary",
        "figure",
        "\\\\begin{table}",
    ]
    for token in forbidden:
        assert token not in source
