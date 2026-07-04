from src.features.build_dataset import build_dataset
from src.evaluate.dataset_report import generate_dataset_report

RAW_PATH = "data/raw_extracted_specimens.csv"
REF_PATH = "data/materials_reference.csv"


def test_generate_dataset_report_writes_expected_sections(tmp_path):
    dataset_path = tmp_path / "dataset.csv"
    report_path = tmp_path / "report.md"
    build_dataset(RAW_PATH, REF_PATH, str(dataset_path))

    generate_dataset_report(str(dataset_path), str(report_path))

    content = report_path.read_text()
    assert "Row count" in content
    assert "Missing-value" in content
    assert "alloy_family" in content
