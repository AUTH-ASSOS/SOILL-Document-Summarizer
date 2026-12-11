import io
import re
from collections import Counter
import docx

def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extracts paragraph and table text from raw DOCX bytes."""
    doc = docx.Document(io.BytesIO(file_bytes))
    sections = []

    # Extract regular paragraphs
    for p in doc.paragraphs:
        text = p.text.strip()
        if text:
            normalized_text = re.sub(r'\s+', ' ', text)
            sections.append(normalized_text)

    # Extract tables
    for table in doc.tables:
        rows = []

        for row in table.rows:
            cells = []
            for cell in row.cells:
                text = re.sub(r'\s+', ' ', cell.text.strip())
                cells.append(text)

            # Preserve the row structure
            rows.append(" | ".join(cells))

        if rows:
            sections.append("\n".join(rows))

    return "\n\n".join(sections)

def strip_batch_boilerplate(doc_texts: list[str], threshold: float = 0.4) -> list[str]:
    """Removes recurring template boilerplate across a batch without cutting sentences."""
    total_docs = len(doc_texts)
    if total_docs < 3:
        return doc_texts

    doc_paragraphs_raw = []
    doc_paragraphs_clean = []

    for text in doc_texts:
        raw_paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        doc_paragraphs_raw.append(raw_paras)

        clean_paras = [
            re.sub(r'\s+', ' ', p.lower().strip())
            for p in raw_paras
            if len(re.findall(r'\w+', p)) >= 5
        ]
        doc_paragraphs_clean.append(set(clean_paras))

    frequency_counter = Counter()
    for para_set in doc_paragraphs_clean:
        frequency_counter.update(para_set)

    cleaned_documents = []
    for raw_paras in doc_paragraphs_raw:
        kept_paras = []
        for para in raw_paras:
            sanitized = re.sub(r'\s+', ' ', para.lower().strip())
            word_count = len(re.findall(r'\w+', para))

            if word_count < 5 or (frequency_counter[sanitized] / total_docs) < threshold:
                kept_paras.append(para)

        cleaned_documents.append("\n\n".join(kept_paras).strip())

    return cleaned_documents
