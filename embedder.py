import os
import json
import time
import numpy as np
from google import genai
from google.genai import types
import config


client = genai.Client(api_key=config.GEMINI_API_KEY)

BATCH_SIZE = 50   #Number of chunks we send to google at once


#Make every list of numbers the same length
def normalize(vectors):
    array = np.array(vectors)
    lengths = np.linalg.norm(array, axis=1, keepdims=True)
    return (array / lengths).tolist()


#Send texts to Gemini in small groups
def embed_texts(texts, task_type):
    all_vectors = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]

        result = client.models.embed_content(
            model=config.EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=config.EMBEDDING_DIMENSIONS,
            ),
        )
        all_vectors.extend(e.values for e in result.embeddings)

        # Short pause between groups, so we don't hit the free-tier speed limit.
        if start + BATCH_SIZE < len(texts):
            time.sleep(1)

    return normalize(all_vectors)


#Convert the text of every chunk into numbers 
def embed_chunks(chunks):
    texts = [chunk["text"] for chunk in chunks]
    return embed_texts(texts, "RETRIEVAL_DOCUMENT")


#Convert User's question into numbers
def embed_query(question):
    return embed_texts([question], "RETRIEVAL_QUERY")[0]


#Test
if __name__ == "__main__":
    for file_name in os.listdir(config.PROCESSED_DATA_DIR):
        if not file_name.endswith(".chunks.json"):
            continue

        #Read all the chunks we saved earlier
        path = os.path.join(config.PROCESSED_DATA_DIR, file_name)
        with open(path, encoding="utf-8") as f:
            chunks = json.load(f)

        #Convert text into number
        start = time.time()
        vectors = embed_chunks(chunks)
        seconds = time.time() - start

        print("=" * 60)
        print(f"File: {file_name}")
        print(f"Chunks embedded: {len(vectors)}")
        print(f"Numbers per chunk: {len(vectors[0])}")
        print(f"First 5 numbers of chunk 0: {[round(x, 3) for x in vectors[0][:5]]}")
        print(f"Time taken: {seconds:.1f} seconds")

        #Which chunks match this question best?
        question = "How can the agreement be terminated?"
        question_vector = embed_query(question)

        scores = np.dot(np.array(vectors), np.array(question_vector))
        best = np.argsort(scores)[::-1][:3]

        print(f"\nTest question: {question}")
        print("Top 3 matching chunks:")
        for rank, i in enumerate(best, start=1):
            m = chunks[i]["metadata"]
            print("-" * 60)
            print(f"{rank}. Score {scores[i]:.3f} | Section {m['section_number']} | "
                  f"Pages {m['page_start']}-{m['page_end']}")
            print(chunks[i]["text"][:150])