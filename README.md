# Legal Doc Bot

A document Q&A system (RAG) for legal contracts.

## What it does
- Reads PDF and Word contracts
- Cleans the text (removes page numbers, headers, footers)
- Splits contracts by legal section, with labels (section, page)
- Extracts defined terms into a glossary
- Embeds chunks with Gemini and stores them in ChromaDB
- Tracks documents: add, update, delete

## Setup
1. `python -m venv venv` and activate it
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and add your Gemini API key
4. Put contracts in `data/data_raw`
5. Run `python manager.py sync`

## Try it
- `python search_test.py` – ask questions
- `python test_pipeline.py` – run all checks

## Status
Phase 2 (ingestion pipeline) complete. Phase 3 (answer generation) in progress.