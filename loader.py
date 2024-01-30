import os


def load_document(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File {file_path} not found.")
    if not os.path.isfile(file_path):
        raise IsADirectoryError(f"{file_path} is not a file.")
    if os.path.splitext(file_path)[1].lower() == ".pdf":
        return _load_pdf(file_path)
    with open(file_path, "r", encoding="utf-8-sig", errors="replace") as f:
        return f.read()


def _load_pdf(file_path):
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF support requires the 'pypdf' package.") from exc
    reader = PdfReader(file_path)
    pages = []
    for page in reader.pages:
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(text)
    return "\n\n".join(pages)
