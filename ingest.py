"""Step 1: read files in ./documents, split into chunks, store them in a local vector DB."""
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")

LOADERS = {".pdf": PyPDFLoader, ".docx": Docx2txtLoader, ".txt": lambda p: TextLoader(p, encoding="utf-8")}

files = [p for p in (BASE / "documents").rglob("*") if p.suffix.lower() in LOADERS]
if not files:
    raise SystemExit("Put a .pdf, .docx or .txt file in the documents/ folder first.")

pages = []
for f in files:
    print("Loading", f.name)
    pages += LOADERS[f.suffix.lower()](str(f)).load()

chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(pages)

shutil.rmtree(BASE / "chroma_db", ignore_errors=True)  # rebuild from scratch each time
Chroma.from_documents(chunks, OpenAIEmbeddings(model="text-embedding-3-small"),
                      persist_directory=str(BASE / "chroma_db"))
print(f"Done: {len(pages)} pages -> {len(chunks)} chunks saved in chroma_db/")
