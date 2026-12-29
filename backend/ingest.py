"""
Add every PDF in the documents/ folder to the vectorstore, without the server.

    python ingest.py

Uses the same code as uploading in the app, so running it again adds no
duplicates and a changed file replaces its old version. Stop the server first.
"""
import os
import sys

from app.config import DOCUMENTS_DIR
from app.pipeline import bootstrap, ingest_documents

names = sorted(f for f in os.listdir(DOCUMENTS_DIR) if f.lower().endswith(".pdf"))
if not names:
    sys.exit(f"No PDF files found in {DOCUMENTS_DIR}")

bootstrap()
result = ingest_documents([(os.path.join(DOCUMENTS_DIR, n), n) for n in names])

for key in ("loaded", "skipped", "failed"):
    print(f"{key:<8}: {', '.join(result[key]) or '-'}")
print(f"chunks added: {result['chunks']}")
