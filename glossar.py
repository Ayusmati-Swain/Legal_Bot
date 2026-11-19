import os
import re
import json
import config


# Finds definitions 
DEFINITION_PATTERN = re.compile(
    r'[“"]([^”"\n]{1,60})[”"]'           
    r'(?:,[^.\n]{0,80}?,)?\s*'            
    r'(?:shall\s+)?(?:means?|refers?\s+to)\b',
    re.IGNORECASE,
)

# Where a definition ends: a new list item "(ii)", a new ARTICLE, or a new section "2.1".
STOP_PATTERN = re.compile(r"\n\s*\(|\nARTICLE\s|\n\d{1,3}\.\d{0,3}\s*[A-Z]")

# Questions that ask for a definition.
QUESTION_PATTERNS = [
    r"what\s+(?:does|do)\s+(?:the\s+term\s+)?[“\"']?(.+?)[”\"']?\s+mean",
    r"what\s+is\s+the\s+(?:definition|meaning)\s+of\s+[“\"']?(.+?)[”\"']?\s*\??$",
    r"(?:define|definition\s+of|meaning\s+of)\s+[“\"']?(.+?)[”\"']?\s*\??$",
]


def extract_definitions(cleaned_pages):
    definitions = {}

    for page in cleaned_pages:
        text = page["text"]
        matches = list(DEFINITION_PATTERN.finditer(text))

        for i, match in enumerate(matches):
            term = match.group(1).strip()

            
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[match.start():end]

        
            stop = STOP_PATTERN.search(body, 1)
            if stop:
                body = body[:stop.start()]

            body = " ".join(body.split())[:1000]

            key = term.lower()
            if key not in definitions:   
                definitions[key] = {
                    "term": term,
                    "definition": body,
                    "page": page["page"],
                    "source": page["source"],
                }

    return list(definitions.values())


def glossary_path(source):
    return os.path.join(config.PROCESSED_DATA_DIR, source + ".glossary.json")


def save_glossary(definitions, source):
    os.makedirs(config.PROCESSED_DATA_DIR, exist_ok=True)
    with open(glossary_path(source), "w", encoding="utf-8") as f:
        json.dump(definitions, f, indent=2, ensure_ascii=False)


def load_all_glossaries():
    all_definitions = []
    for file_name in os.listdir(config.PROCESSED_DATA_DIR):
        if file_name.endswith(".glossary.json"):
            path = os.path.join(config.PROCESSED_DATA_DIR, file_name)
            with open(path, encoding="utf-8") as f:
                all_definitions.extend(json.load(f))
    return all_definitions


def find_term(question):
    for pattern in QUESTION_PATTERNS:
        match = re.search(pattern, question.strip(), re.IGNORECASE)
        if match:
            term = match.group(1).strip()
            return re.sub(r"^(the|a|an)\s+", "", term, flags=re.IGNORECASE)
    return None


def lookup(term):
    wanted = term.lower().rstrip("s")   # "Affiliates" also finds "Affiliate"
    definitions = load_all_glossaries()

    exact = [d for d in definitions if d["term"].lower().rstrip("s") == wanted]
    if exact:
        return exact
    return [d for d in definitions if wanted in d["term"].lower()]