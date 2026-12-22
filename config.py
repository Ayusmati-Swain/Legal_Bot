import os
from dotenv import load_dotenv

load_dotenv()   

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Folders
RAW_DATA_DIR = "data/data_raw"
PROCESSED_DATA_DIR = "data/data_processed"
VECTOR_DB_DIR = "vectordb"
REGISTRY_PATH = "data/registry.json"

# Chunking settings
CHUNK_SIZE = 1500       # maximum letters in one piece
CHUNK_OVERLAP = 200     # letters shared between two pieces
MIN_CHUNK_SIZE = 200    # pieces smaller than this get joined with the next one

# Embedding settings
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768   # how many numbers per chunk

REGISTRY_PATH = "data/registry.json"

# Answer generation settings
LLM_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]
TOP_K_RETRIEVE = 10             
TOP_K_RERANK = 4                 