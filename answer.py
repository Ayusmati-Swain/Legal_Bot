import os
import re
import json
from google import genai
from google.genai import types, errors

import config
from embedder import embed_query
from store import client as db, list_document_collections, collection_name_for
from glossar import find_term, lookup


llm = genai.Client(api_key=config.GEMINI_API_KEY)

NOT_FOUND = "I could not find this information in the uploaded documents."

#Send a prompt to Gemini and return its text
def ask_llm(prompt, system=None, json_mode=False):
    """Send a prompt to Gemini. If a model fails, try the next one."""
    settings = types.GenerateContentConfig(
        temperature=0,   # 0 = no creativity, same answer every time
        system_instruction=system,
        response_mime_type="application/json" if json_mode else "text/plain",
    )

    last_error = None
    for model in config.LLM_MODELS:
        try:
            response = llm.models.generate_content(
                model=model, contents=prompt, config=settings
            )
            return (response.text or "").strip()
        except Exception as error:   # busy, blocked, or too slow: try the next model
            print(f"   ({model} failed: {str(error)[:60]}... trying the next model)")
            last_error = error

    raise last_error   #when every model fails

def short_name(source):
    return os.path.splitext(source)[0].split("_")[-1]

#Return (document name, sections, pages) for one chunk
def citation_label(meta): 
    if meta["page_start"] == meta["page_end"]:
        pages = str(meta["page_start"])
    else:
        pages = f"{meta['page_start']}-{meta['page_end']}"
    return short_name(meta["source"]), meta["section_number"], pages


#1. Rewrite the question

def rewrite_query(question):
    prompt = (
        "Rewrite this question about a legal contract as a short search query. "
        "Use the words a contract would use. Return only the query, on one line.\n\n"
        f"Question: {question}"
    )
    try:
        return ask_llm(prompt).split("\n")[0]
    except Exception:
        return question   # if Gemini fails, just use the original question


#2. Search 

def retrieve(question, only_source=None):
    rewritten = rewrite_query(question)
    vector = embed_query(question + "\n" + rewritten)

    names = [collection_name_for(only_source)] if only_source else list_document_collections()

    hits = []
    for name in names:
        collection = db.get_collection(name)
        result = collection.query(
            query_embeddings=[vector],
            n_results=min(config.TOP_K_RETRIEVE, collection.count()),
        )
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            hits.append({"text": text, "metadata": meta, "score": 1 - distance / 2})

    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:config.TOP_K_RETRIEVE], rewritten

#If it's a 'what does X mean?' question, add the definition as a source
def glossary_sources(question, only_source=None):
    term = find_term(question)
    if not term:
        return []
    sources = []
    for d in lookup(term):
        if only_source and d["source"] != only_source:
            continue
        sources.append({
            "text": d["definition"],
            "metadata": {"source": d["source"], "section_number": "Definitions",
                         "page_start": d["page"], "page_end": d["page"]},
        })
    return sources


#3. Rerank 

#Let Gemini score each chunk 0-10. Keep only the best ones
def rerank(question, hits):
    if len(hits) <= config.TOP_K_RERANK:
        return hits

    passages = "\n\n".join(f"[{i}] {h['text'][:1200]}" for i, h in enumerate(hits))
    prompt = (
        f"Question: {question}\n\nPassages:\n{passages}\n\n"
        "Rate how well each passage helps answer the question, "
        "from 0 (not at all) to 10 (directly answers it). "
        'Return JSON only, like: [{"id": 0, "score": 7}, {"id": 1, "score": 2}]'
    )
    try:
        items = json.loads(ask_llm(prompt, json_mode=True))
        scores = {int(item["id"]): float(item["score"]) for item in items}
    except Exception:
        return hits[:config.TOP_K_RERANK]   # if anything fails, keep the search order

    for i, hit in enumerate(hits):
        hit["rerank_score"] = scores.get(i, 0)
    hits.sort(key=lambda h: h["rerank_score"], reverse=True)
    return hits[:config.TOP_K_RERANK]


#4. The strict prompt 

SYSTEM_PROMPT = f"""You are a legal document assistant. You extract and present what contracts say. You never give legal advice.

Rules:
1. Answer ONLY from the SOURCES given. Never use outside knowledge.
2. After every fact, add a citation in exactly this format: [Document Name, Section X, Page Y]
   Example: [Content License Agreement, Section 8.2.1, Page 8]
   - Copy the Document Name exactly as written in the source.
   - Use ONE section and ONE page per citation, taken from that source's "Sections" and "Pages" fields,
     or a more specific clause number that appears in the source text (for example 8.2.1).
3. If the sources do not contain the answer, reply exactly: "{NOT_FOUND}"
4. Never speculate, guess, or give opinions or legal advice. If the user asks for advice
   (for example "should I sign?"), say that you can only report what the documents state,
   then report the relevant clauses.
5. Tone: formal, precise, and concise. Quote the exact contract wording where the words matter."""


def build_prompt(question, sources):
    blocks = []
    for i, source in enumerate(sources, start=1):
        doc, sections, pages = citation_label(source["metadata"])
        blocks.append(
            f"SOURCE {i}\nDocument Name: {doc}\nSections: {sections}\n"
            f"Pages: {pages}\nText:\n{source['text']}"
        )
    return "SOURCES:\n\n" + "\n\n---\n\n".join(blocks) + f"\n\nQUESTION: {question}"


#6. Check the citations 

CITATION_PATTERN = re.compile(
    r"\[([^\[\]]+?),\s*(?:Section\s+)?([^,\[\]]+?),\s*Pages?\s+(\d+)(?:\s*[-–]\s*\d+)?\]",
    re.IGNORECASE,
)

def normalize_section(text):
    text = text.strip().lower().rstrip(".")
    return re.sub(r"^article\s+", "art. ", text)


def allowed_sections(source):
    meta = source["metadata"]
    allowed = {normalize_section(p) for p in str(meta["section_number"]).split(",")}
    # Allow clause numbers written at the start of a line, like 8.2.1
    allowed |= set(re.findall(r"(?m)^\s*(\d{1,3}(?:\.\d{1,3})+)", source["text"]))
    return allowed


def citation_is_real(doc, section, page, sources):
    for source in sources:
        meta = source["metadata"]
        name = short_name(meta["source"]).lower()
        if ((doc.lower() in name or name in doc.lower())
                and normalize_section(section) in allowed_sections(source)
                and meta["page_start"] <= page <= meta["page_end"]):
            return True
    return False

#Keep real citations. Remove invented ones and report them
def verify_citations(answer, sources):
    warnings = []

    def check(match):
        doc, section, page = match.group(1).strip(), match.group(2).strip(), int(match.group(3))
        if citation_is_real(doc, section, page, sources):
            return match.group(0)
        warnings.append(f"Removed a citation that is not in the sources: {match.group(0)}")
        return "[CITATION REMOVED: not found in sources]"

    checked = CITATION_PATTERN.sub(check, answer)

    if NOT_FOUND not in answer and not CITATION_PATTERN.search(answer):
        warnings.append("The answer has no citations. Treat it with care.")

    return checked, warnings


#5. Put it all together 

def answer_question(question, only_source=None):
    hits, rewritten = retrieve(question, only_source)
    if not hits:
        return {"answer": NOT_FOUND, "sources": [], "warnings": [], "rewritten": rewritten}

    sources = glossary_sources(question, only_source) + rerank(question, hits)
    raw_answer = ask_llm(build_prompt(question, sources), system=SYSTEM_PROMPT)
    answer, warnings = verify_citations(raw_answer, sources)

    return {"answer": answer, "sources": sources, "warnings": warnings, "rewritten": rewritten}