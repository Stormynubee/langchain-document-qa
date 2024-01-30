import pytest

from loader import load_document


def _build_pdf(text):
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n".encode())
        pdf.extend(body + b"\nendobj\n")
    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode()
    )
    return bytes(pdf)


def test_load_text_file(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("Hello world", encoding="utf-8")
    assert load_document(str(path)) == "Hello world"


def test_load_text_file_strips_utf8_bom(tmp_path):
    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbfHello BOM")
    assert load_document(str(path)) == "Hello BOM"


def test_load_unicode_text_file(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("café 日本語", encoding="utf-8")
    assert load_document(str(path)) == "café 日本語"


def test_load_pdf_file(tmp_path):
    path = tmp_path / "sample.pdf"
    path.write_bytes(_build_pdf("Hello PDF document"))
    assert "Hello PDF document" in load_document(str(path))


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_document(str(tmp_path / "missing.txt"))


def test_directory_raises(tmp_path):
    with pytest.raises(IsADirectoryError):
        load_document(str(tmp_path))
