import fitz  # PyMuPDF


def extract_page_image(pdf_path: str, page_number: int, output_path: str, dpi: int = 300) -> str:
    doc = fitz.open(pdf_path)
    try:
        page = doc[page_number]
        pixmap = page.get_pixmap(dpi=dpi)
        pixmap.save(output_path)
    finally:
        doc.close()
    return output_path
