import re
import chromadb
import config


# Connect to vectordb
client = chromadb.PersistentClient(path=config.VECTOR_DB_DIR)

#Make collection name from file name
def collection_name_for(source):
    name = re.sub(r"[^a-zA-Z0-9._-]", "_", source.lower())
    name = name[:200].strip("._-")
    if len(name) < 3:
        name = "doc_" + name
    return name


#Save one document's chunks, numbers and labels in its own collection
def store_chunks(chunks, vectors):
    source = chunks[0]["metadata"]["source"]
    name = collection_name_for(source)

    # If this document was saved before, remove the old version first.
    try:
        client.delete_collection(name)
    except Exception:
        pass   

    collection = client.create_collection(
        name=name,
        metadata={
            "source": source,
            "embedding_model": config.EMBEDDING_MODEL,
        },
    )

    collection.add(
        ids=[f"{name}_chunk_{c['metadata']['chunk_position']}" for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=vectors,
        metadatas=[c["metadata"] for c in chunks],
    )

    return collection


#Return the names of all collections 
def list_document_collections():
    names = []
    for item in client.list_collections():
        # Different ChromaDB versions return names or objects. Handle both.
        name = item if isinstance(item, str) else item.name
        collection = client.get_collection(name)
        meta = collection.metadata or {}
        if meta.get("embedding_model") == config.EMBEDDING_MODEL:
            names.append(name)
    return names


#Search all saved documents and return the best matching chunks
def search(question_vector, n_results=3):
    hits = []

    for name in list_document_collections():
        collection = client.get_collection(name)
        result = collection.query(
            query_embeddings=[question_vector],
            n_results=min(n_results, collection.count()),
        )

        for text, meta, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            hits.append({
                "text": text,
                "metadata": meta,
                "score": 1 - distance / 2,
            })

    # Best matches first, from all documents together.
    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:n_results]


#Test
if __name__ == "__main__":
    import os
    import json
    from embedder import embed_chunks

    for file_name in os.listdir(config.PROCESSED_DATA_DIR):
        if not file_name.endswith(".chunks.json"):
            continue

        path = os.path.join(config.PROCESSED_DATA_DIR, file_name)
        with open(path, encoding="utf-8") as f:
            chunks = json.load(f)

        vectors = embed_chunks(chunks)
        collection = store_chunks(chunks, vectors)

        print("=" * 60)
        print(f"Saved: {file_name}")
        print(f"Collection name: {collection.name}")
        print(f"Chunks in collection: {collection.count()}")

    print("\nAll document collections in the database:")
    for name in list_document_collections():
        print(" -", name)