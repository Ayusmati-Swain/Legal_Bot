import re
from collections import Counter

WATERMARK_WORDS = {"draft", "confidential", "sample", "copy", "do not copy"}

#Return True if a line is only a page number
def is_page_number(line):
    line = line.strip().lower()
    patterns = [
        r"^\d+$",                      # 5
        r"^page\s+\d+$",               # Page 5
        r"^page\s+\d+\s+of\s+\d+$",    # Page 5 of 20
        r"^-\s*\d+\s*-$",              # - 5 -
        r"^\d+\s*/\s*\d+$",            # 5 / 20
    ]
    return any(re.match(p, line) for p in patterns)


def is_watermark(line):
    return line.strip().lower() in WATERMARK_WORDS


def find_headers_footers(pages):
    if len(pages) < 3:
        return set()   

    counter = Counter()
    for page in pages:
        # Count each line once per page.
        unique_lines = {line.strip() for line in page["text"].split("\n") if line.strip()}
        counter.update(unique_lines)

    # A line on more than half the pages is a header or footer.
    limit = len(pages) / 2
    return {line for line, count in counter.items() if count > limit}


#Clean the text of one page
def clean_text(text, repeated_lines):
    clean_lines = []

    for line in text.split("\n"):
        stripped = line.strip()

        if stripped in repeated_lines:
            continue
        if is_page_number(stripped):
            continue
        if is_watermark(stripped):
            continue

        
        stripped = re.sub(r"[ \t]+", " ", stripped)
        clean_lines.append(stripped)

    text = "\n".join(clean_lines)

    
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


#Clean all pages of one document
def clean_document(pages):
    repeated_lines = find_headers_footers(pages)

    cleaned_pages = []
    for page in pages:
        cleaned_pages.append({
            "text": clean_text(page["text"], repeated_lines),
            "page": page["page"],
            "source": page["source"],
        })

    return cleaned_pages


#Test``
if __name__ == "__main__":
    import os
    import config
    from loader import load_document

    # This pattern finds section numbers like 3, 3.2, 3.2(a)
    section_pattern = r"\b\d+(\.\d+)+(\([a-z]\))?"

    for file_name in os.listdir(config.RAW_DATA_DIR):
        file_path = os.path.join(config.RAW_DATA_DIR, file_name)

        pages = load_document(file_path)
        cleaned = clean_document(pages)

        before = " ".join(p["text"] for p in pages)
        after = " ".join(p["text"] for p in cleaned)

        print("=" * 50)
        print(f"File: {file_name}")
        print(f"Characters before cleaning: {len(before)}")
        print(f"Characters after cleaning:  {len(after)}")
        print(f"Section numbers before: {len(re.findall(section_pattern, before))}")
        print(f"Section numbers after:  {len(re.findall(section_pattern, after))}")
        print(f"Removed as header/footer: {find_headers_footers(pages)}")
        print("\nCleaned page 1 (first 500 characters):")
        print(cleaned[0]["text"][:500])