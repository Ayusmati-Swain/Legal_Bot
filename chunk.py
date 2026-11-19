import os
import re
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config


#This pattern finds section headings 
NUMBER_HEADING = re.compile(
    r"^(?:Section\s+|SECTION\s+)?(\d{1,3}(?:\.\d{1,3})+|\d{1,3}\.)\s*([A-Z(].*)$"
)

#Headings with words, like "ARTICLE FOUR SERVICE FEE"
ARTICLE_HEADING = re.compile(r"^ARTICLE\s+\S+")

NUMBER_WORDS = {
    "ONE": 1, "TWO": 2, "THREE": 3, "FOUR": 4, "FIVE": 5,
    "SIX": 6, "SEVEN": 7, "EIGHT": 8, "NINE": 9, "TEN": 10,
    "ELEVEN": 11, "TWELVE": 12, "THIRTEEN": 13, "FOURTEEN": 14,
    "FIFTEEN": 15, "SIXTEEN": 16, "SEVENTEEN": 17, "EIGHTEEN": 18,
    "NINETEEN": 19, "TWENTY": 20,
}

#Turn 'ARTICLE ELEVENAPPLICABLE LAW' into 'Art. 11'
def article_number(line):
    rest = line.strip()[len("ARTICLE"):].strip().upper()

    digits = re.match(r"\d+", rest)
    if digits:
        return f"Art. {digits.group()}"

    #Check longer words first, so "SEVENTEEN" is not read as "SEVEN".
    for word in sorted(NUMBER_WORDS, key=len, reverse=True):
        if rest.startswith(word):
            return f"Art. {NUMBER_WORDS[word]}"

    return line.strip()[:40]   

#Cuts long text into pieces with overlap.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=config.CHUNK_SIZE,
    chunk_overlap=config.CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)

#Go through all lines and start a new section at every heading
def find_sections(pages):
    sections = []
    current = {
        "number": "0",
        "title": "Preamble",          # the text before the first section
        "lines": [],
        "page_start": pages[0]["page"],
        "page_end": pages[0]["page"],
    }

    for page in pages:
        for line in page["text"].split("\n"):
            stripped = line.strip()
            number_match = NUMBER_HEADING.match(stripped)
            article_match = ARTICLE_HEADING.match(stripped)

            if number_match:
                number = number_match.group(1).rstrip(".")
                title = number_match.group(2)[:100]
            elif article_match:
                number = article_number(stripped)
                title = stripped[:100]
            else:
                number = None

            if number:
                # A new heading: save the old section, start a new one.
                if current["lines"]:
                    sections.append(current)
                current = {
                    "number": number,
                    "title": title,
                    "lines": [line],
                    "page_start": page["page"],
                    "page_end": page["page"],
                }
            else:
                current["lines"].append(line)
                current["page_end"] = page["page"]

    if current["lines"]:
        sections.append(current)

    return sections

#Put the text and its label together
def make_chunk(text, source, number, title, page_start, page_end, position):
    return {
        "text": text,
        "metadata": {
            "source": source,
            "section_number": number,
            "section_title": title,
            "page_start": page_start,
            "page_end": page_end,
            "chunk_position": position,
        },
    }

#One section = one piece. Long sections get cut further
def chunk_by_sections(sections, source):
    chunks = []
    waiting_text = ""   # small sections waiting to be joined with the next one
    waiting = []        # the labels of those small sections

    for section in sections:
        text = "\n".join(section["lines"]).strip()
        if not text:
            continue

        group = waiting + [section]
        if waiting_text:
            text = waiting_text + "\n" + text

        # Too small? Keep waiting and join it with the next section.
        if len(text) < config.MIN_CHUNK_SIZE:
            waiting_text, waiting = text, group
            continue
        waiting_text, waiting = "", []

        # Keep ALL labels of the joined sections, e.g. "Art. 11, 11.1, 11.2"
        numbers = ", ".join(s["number"] for s in group)
        title = group[0]["title"]
        page_start = group[0]["page_start"]
        page_end = group[-1]["page_end"]

        if len(text) <= config.CHUNK_SIZE:
            pieces = [text]
        else:
            pieces = splitter.split_text(text)

        for piece in pieces:
            chunks.append(make_chunk(
                piece, source, numbers, title,
                page_start, page_end, len(chunks),
            ))

    # Small sections left at the very end get added to the last chunk.
    if waiting_text:
        leftover = ", ".join(s["number"] for s in waiting)
        if chunks:
            chunks[-1]["text"] += "\n" + waiting_text
            chunks[-1]["metadata"]["section_number"] += ", " + leftover
        else:
            chunks.append(make_chunk(
                waiting_text, source, leftover, waiting[0]["title"],
                waiting[0]["page_start"], waiting[-1]["page_end"], 0,
            ))

    return chunks

def chunk_by_pages(pages, source):
    chunks = []
    for page in pages:
        for piece in splitter.split_text(page["text"]):
            chunks.append(make_chunk(
                piece, source, "unknown", "unknown",
                page["page"], page["page"], len(chunks),
            ))
    return chunks

#Pick the best method for this document
def chunk_document(cleaned_pages):
    source = cleaned_pages[0]["source"]
    sections = find_sections(cleaned_pages)

    if len(sections) >= 3:
        return chunk_by_sections(sections, source), "section-aware"
    else:
        return chunk_by_pages(cleaned_pages, source), "backup (by page)"

#Save the chunks as a file in data/data_processed
def save_chunks(chunks, source):
    os.makedirs(config.PROCESSED_DATA_DIR, exist_ok=True)
    path = os.path.join(config.PROCESSED_DATA_DIR, source + ".chunks.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    return path


#Test
if __name__ == "__main__":
    from loader import load_document
    from cleaner import clean_document

    for file_name in os.listdir(config.RAW_DATA_DIR):
        file_path = os.path.join(config.RAW_DATA_DIR, file_name)

        pages = load_document(file_path)
        cleaned = clean_document(pages)
        chunks, method = chunk_document(cleaned)
        saved_to = save_chunks(chunks, file_name)

        sizes = [len(c["text"]) for c in chunks]

        print("=" * 60)
        print(f"File: {file_name}")
        print(f"Method used: {method}")
        print(f"Number of chunks: {len(chunks)}")
        print(f"Smallest: {min(sizes)}  Biggest: {max(sizes)}  "
              f"Average: {sum(sizes) // len(sizes)} letters")
        print(f"Saved to: {saved_to}")

        print("\nFirst 3 chunks:")
        for chunk in chunks[:3]:
            m = chunk["metadata"]
            print("-" * 60)
            print(f"Chunk {m['chunk_position']} | Section {m['section_number']}: "
                  f"{m['section_title'][:50]} | Pages {m['page_start']}-{m['page_end']}")
            print(chunk["text"][:200])