from embedder import embed_query
from store import search
from glossar import find_term, lookup


print("Ask a question about your contracts. Press Enter on an empty line to stop.\n")

while True:
    question = input("Your question: ").strip()
    if not question:
        break

    # 1. Is it a "what does X mean?" question? Then check the glossary first.
    term = find_term(question)
    if term:
        found = lookup(term)
        if found:
            print(f"\nFrom the Definitions section ({len(found)} found):")
            for d in found:
                print("-" * 60)
                print(f"{d['term']} | {d['source'][:40]}... | Page {d['page']}")
                print("  ", d["definition"])
            print()
            continue
        print(f"('{term}' is not in the glossary. Searching the full text instead.)")

    # 2. Normal search by meaning.
    hits = search(embed_query(question), n_results=3)
    for rank, hit in enumerate(hits, start=1):
        m = hit["metadata"]
        print("-" * 60)
        print(f"{rank}. Score {hit['score']:.3f} | {m['source'][:40]}...")
        print(f"   Section {m['section_number']} | Pages {m['page_start']}-{m['page_end']}")
        print("  ", hit["text"][:200].replace("\n", " "))
    print()