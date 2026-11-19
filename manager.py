import os
import sys
import json
import hashlib
from datetime import datetime

import config
from loader import load_document
from cleaner import clean_document
from chunk import chunk_document, save_chunks
from embedder import embed_chunks
from store import client, store_chunks, collection_name_for
from glossar import extract_definitions, save_glossary, glossary_path


SUPPORTED_TYPES = (".pdf", ".docx")


#The register

#Read the register file. Return an empty one if it doesn't exist yet
def load_registry():
    if not os.path.exists(config.REGISTRY_PATH):
        return {}
    with open(config.REGISTRY_PATH, encoding="utf-8") as f:
        return json.load(f)


#Write registered file
def save_registry(registry):
    os.makedirs(os.path.dirname(config.REGISTRY_PATH), exist_ok=True)
    with open(config.REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)


def fingerprint(file_path):
    with open(file_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


#The main actions 

#Run the full pipeline
def ingest(file_name):
    path = os.path.join(config.RAW_DATA_DIR, file_name)

    pages = load_document(path)
    cleaned = clean_document(pages)

    chunks, method = chunk_document(cleaned)
    save_chunks(chunks, file_name)

    definitions = extract_definitions(cleaned)
    save_glossary(definitions, file_name)

    vectors = embed_chunks(chunks)
    store_chunks(chunks, vectors)

    registry = load_registry()
    registry[file_name] = {
        "collection": collection_name_for(file_name),
        "fingerprint": fingerprint(path),
        "chunks": len(chunks),
        "definitions": len(definitions),
        "method": method,
        "embedding_model": config.EMBEDDING_MODEL,
        "updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    save_registry(registry)

    print(f"   Done: {len(chunks)} chunks ({method}), {len(definitions)} definitions")


#Process the new and changed files
def sync(force=False):
    registry = load_registry()
    files = sorted(
        f for f in os.listdir(config.RAW_DATA_DIR)
        if f.lower().endswith(SUPPORTED_TYPES)
    )

    if not files:
        print("No PDF or Word files found in", config.RAW_DATA_DIR)
        return

    for file_name in files:
        path = os.path.join(config.RAW_DATA_DIR, file_name)
        entry = registry.get(file_name)

        if force:
            print(f"REBUILD:   {file_name}")
            ingest(file_name)
        elif entry is None:
            print(f"NEW:       {file_name}")
            ingest(file_name)
        elif entry["fingerprint"] != fingerprint(path):
            print(f"CHANGED:   {file_name}")
            ingest(file_name)
        elif entry["embedding_model"] != config.EMBEDDING_MODEL:
            print(f"NEW MODEL: {file_name}")
            ingest(file_name)
        else:
            print(f"SKIPPED:   {file_name} (no changes)")

    # Files in the register whose PDF is gone from data_raw.
    for file_name in registry:
        if file_name not in files:
            print(f"MISSING:   {file_name} is in the database, but the file is gone.")
            print("           Use 'python manager.py delete <number>' to remove it.")


#Show all documents in the register, with a number for each
def list_documents():
    registry = load_registry()
    if not registry:
        print("No documents yet. Run: python manager.py sync")
        return

    print(f"{'#':<4}{'Chunks':<8}{'Defs':<6}{'Updated':<18}Name")
    for number, name in enumerate(sorted(registry), start=1):
        entry = registry[name]
        print(f"{number:<4}{entry['chunks']:<8}{entry.get('definitions', '-'):<6}"
              f"{entry['updated']:<18}{name}")


#Delete one document from everywhere
def delete_document(number_text):
    registry = load_registry()
    names = sorted(registry)

    if not number_text.isdigit() or not 1 <= int(number_text) <= len(names):
        print("Please give a valid number. See: python manager.py list")
        return

    name = names[int(number_text) - 1]
    answer = input(
        f"Delete '{name}'?\n"
        "This removes it from the database AND deletes the file from data_raw.\n"
        "Type yes to confirm: "
    )
    if answer.strip().lower() != "yes":
        print("Cancelled. Nothing was deleted.")
        return

    # 1. Remove from the database.
    try:
        client.delete_collection(registry[name]["collection"])
    except Exception:
        pass

    # 2. Remove the chunks file, the glossary file and the original file.
    for path in (
        os.path.join(config.PROCESSED_DATA_DIR, name + ".chunks.json"),
        glossary_path(name),
        os.path.join(config.RAW_DATA_DIR, name),
    ):
        if os.path.exists(path):
            os.remove(path)

    # 3. Remove from the register.
    del registry[name]
    save_registry(registry)

    print(f"Deleted: {name}")


#Commands

if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""

    if command == "sync":
        sync()
    elif command == "rebuild":
        sync(force=True)
    elif command == "list":
        list_documents()
    elif command == "delete" and len(sys.argv) > 2:
        delete_document(sys.argv[2])
    else:
        print("How to use:")
        print("  python manager.py sync        process new and changed files")
        print("  python manager.py rebuild     process ALL files again")
        print("  python manager.py list        show all documents")
        print("  python manager.py delete 2    delete document number 2")