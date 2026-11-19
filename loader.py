import os
import pdfplumber
from docx import Document
import config

#Read a PDF and return one item per page
def load_pdf(file_path):
    pages = []
    file_name = os.path.basename(file_path)

    with pdfplumber.open(file_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            pages.append({
                "text": text,
                "page": page_number,
                "source": file_name,
            })

    return pages


#Read word file and return as one item
def load_docx(file_path):
    file_name = os.path.basename(file_path)
    doc = Document(file_path)

    paragraphs = [p.text for p in doc.paragraphs]
    text = "\n".join(paragraphs)

    return [{
        "text": text,
        "page": 1,
        "source": file_name,
    }]


#Check file type and use the right tool
def load_document(file_path):
    if file_path.lower().endswith(".pdf"):
        return load_pdf(file_path)
    elif file_path.lower().endswith(".docx"):
        return load_docx(file_path)
    else:
        raise ValueError(f"File type not supported: {file_path}")



#Test
if __name__ == "__main__":
    for file_name in os.listdir(config.RAW_DATA_DIR):
        file_path = os.path.join(config.RAW_DATA_DIR, file_name)
        pages = load_document(file_path)

        print("=" * 50)
        print(f"File: {file_name}")
        print(f"Number of pages: {len(pages)}")
        print("First 300 characters of page 1:")
        print(pages[0]["text"][:300])