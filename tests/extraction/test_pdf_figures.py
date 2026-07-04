import os

from src.extraction.pdf_figures import extract_page_image

WAN_PDF = "research_paper/1-s2.0-S026412752400649X-main.pdf"


def test_extract_page_image_creates_nonempty_png(tmp_path):
    output_path = tmp_path / "page1.png"
    result = extract_page_image(WAN_PDF, page_number=0, output_path=str(output_path), dpi=150)

    assert result == str(output_path)
    assert os.path.exists(output_path)
    assert os.path.getsize(output_path) > 1000


def test_extract_page_image_respects_dpi_via_larger_file(tmp_path):
    low_path = tmp_path / "low.png"
    high_path = tmp_path / "high.png"
    extract_page_image(WAN_PDF, page_number=0, output_path=str(low_path), dpi=72)
    extract_page_image(WAN_PDF, page_number=0, output_path=str(high_path), dpi=300)

    assert os.path.getsize(high_path) > os.path.getsize(low_path)
