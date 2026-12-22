from answer import answer_question, citation_label
from manager import load_registry


def choose_document():
    names = sorted(load_registry())
    print("0  All documents")
    for number, name in enumerate(names, start=1):
        print(f"{number}  {name}")
    choice = input("Search in which document? Number: ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(names):
        return names[int(choice) - 1]
    return None


print("Legal Doc Bot")
print("Type a question. Type 'doc' to pick one document. Press Enter on an empty line to stop.")

only_source = None

while True:
    question = input("\nYour question: ").strip()
    if not question:
        break

    if question.lower() == "doc":
        only_source = choose_document()
        print("Now searching in:", only_source or "all documents")
        continue

    result = answer_question(question, only_source)

    print(f"\n(Search query used: {result['rewritten']})")
    print("\nANSWER:")
    print(result["answer"])

    if result["warnings"]:
        print("\nWARNINGS:")
        for warning in result["warnings"]:
            print(" -", warning)

    print("\nSources given to the AI:")
    for source in result["sources"]:
        doc, sections, pages = citation_label(source["metadata"])
        print(f" - {doc} | Section {sections} | Page {pages}")