import chromadb

client = chromadb.PersistentClient(path="vectordb")
collection = client.get_or_create_collection(name="documents")

collection.add(
    ids = ["1", "2", "3"],
    documents = [
        "The cat is on the mat.",
        "The cat likes to drink milk.",
        "The cat is climbing on the door"
    ]
)

results = collection.query(query_texts=["Where is the cat?"], n_results=1)
print(results["documents"])