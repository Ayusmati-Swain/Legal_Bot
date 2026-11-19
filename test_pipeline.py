import os
import re
import json

import config
from loader import load_document
from cleaner import clean_document
from embedder import embed_query
from store import client, search
from glossar import lookup
from manager import load_registry


#These tests fit the Phoenix contract. Change them when you test other contracts.
#Each line: (question, a part of the section label we expect in the top 3 results)
TEST_QUESTIONS = [
    ("How can the agreement be terminated?", "8."),
    ("Which law governs this contract?", "11.1"),
    ("What happens in case of an earthquake or flood?", "Art. 10"),
]
TEST_TERMS = ["Affiliate", "Business Day", "Taxes"]

SECTION_PATTERN = re.compile(r"\b\d{1,3}(?:\.\d{1,3})+")

results = []

#Print pass or fail for one check
def check(name, ok, detail=""):
    results.append(ok)
    status = "PASS" if ok else "FAIL"
    print(f"{status}  {name}" + (f"  ({detail})" if detail else ""))


registry = load_registry()
if not registry:
    print("No documents in the register. Run: python manager.py sync")

for file_name, entry in registry.items():
    print("=" * 60)
    print(file_name)

    # 1. Is the chunks file there?
    chunks_path = os.path.join(config.PROCESSED_DATA_DIR, file_name + ".chunks.json")
    if not os.path.exists(chunks_path):
        check("Chunks file exists", False)
        continue
    with open(chunks_path, encoding="utf-8") as f:
        chunks = json.load(f)
    check("Chunks file exists", True)

    # 2. Same number of chunks in the file, the database and the register?
    collection = client.get_collection(entry["collection"])
    db_count = collection.count()
    check(
        "Chunk count matches everywhere",
        len(chunks) == db_count == entry["chunks"],
        f"file {len(chunks)}, database {db_count}, register {entry['chunks']}",
    )

    # 3. Does every chunk have a full label?
    needed = ["source", "section_number", "section_title",
              "page_start", "page_end", "chunk_position"]
    bad = [c["metadata"].get("chunk_position") for c in chunks
           if any(c["metadata"].get(k) in (None, "") for k in needed)]
    check("Every chunk has a full label", not bad,
          f"chunks with missing labels: {bad}" if bad else "")

    # 4. Is any chunk too big?
    limit = config.CHUNK_SIZE + config.MIN_CHUNK_SIZE
    too_big = [c["metadata"]["chunk_position"] for c in chunks if len(c["text"]) > limit]
    check(f"No chunk over {limit} letters", not too_big,
          f"too big: {too_big}" if too_big else "")

    # 5. Is any section number lost between the document and the chunks?
    raw_path = os.path.join(config.RAW_DATA_DIR, file_name)
    if os.path.exists(raw_path):
        cleaned = clean_document(load_document(raw_path))
        in_doc = set(SECTION_PATTERN.findall(" ".join(p["text"] for p in cleaned)))
        in_chunks = set(SECTION_PATTERN.findall(" ".join(c["text"] for c in chunks)))
        lost = sorted(in_doc - in_chunks)
        check("No section number lost", not lost,
              f"{len(in_doc)} found, lost: {lost}" if lost else f"{len(in_doc)} found")

    # 6. Are the embeddings really stored?
    stored = collection.get(limit=1, include=["embeddings"])
    size = len(stored["embeddings"][0])
    check("Embeddings stored", size == config.EMBEDDING_DIMENSIONS,
          f"{size} numbers per chunk")


# 7. Do test questions find the right sections?
print("=" * 60)
print("Search tests")
for question, expected in TEST_QUESTIONS:
    hits = search(embed_query(question), n_results=3)
    labels = [h["metadata"]["section_number"] for h in hits]
    check(question, any(expected in label for label in labels), f"top 3: {labels}")


# 8. Are the definitions in the glossary?
print("=" * 60)
print("Glossary tests")
for term in TEST_TERMS:
    found = lookup(term)
    check(f"Glossary has '{term}'", bool(found),
          found[0]["definition"][:70] + "..." if found else "")


print("=" * 60)
print(f"RESULT: {sum(results)} of {len(results)} checks passed")