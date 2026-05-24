"""
PDF 提取与文本切分
"""
import re
import pdfplumber


def extract_text(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        text = ""
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def clean_text(text):
    text = re.sub(r'\[[\d,\s-]+\]', '', text)
    text = re.sub(r'\(\w+\s*et\s*al\.,?\s*\d{4}\)', '', text)
    text = re.sub(r'(Fig\.?\s*\d+|Figure\s*\d+|Table\s*\d+)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'(?<![.!?:])\n(?!\n)', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)
    return text.strip()


def chunk_text(text, source_name, chunk_size=500, overlap=100):
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    chunks = []
    chunk_id = 0

    for para in paragraphs:
        words = para.split()
        if len(words) <= chunk_size:
            if len(' '.join(words)) > 20:
                chunks.append({
                    "content": ' '.join(words),
                    "source": source_name,
                    "chunk_id": chunk_id
                })
                chunk_id += 1
        else:
            start = 0
            while start < len(words):
                segment = words[start:start + chunk_size]
                if len(segment) < 10:
                    break
                chunks.append({
                    "content": ' '.join(segment),
                    "source": source_name,
                    "chunk_id": chunk_id
                })
                chunk_id += 1
                start += chunk_size - overlap
    return chunks
