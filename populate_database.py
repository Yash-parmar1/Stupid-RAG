"""Read the files in data/ and sec_data/ and keep their search indexes up to date.

Run directly (python populate_database.py) or use /load inside query_data.py.
Only new or changed files are processed, and removed files are dropped.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from docx import Document as WordDocument
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pptx import Presentation
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
CHROMA_PATH = BASE_DIR / "chroma"
# mode name -> folder of files. Each has its own index.
LIBRARIES = {"college": BASE_DIR / "data", "security": BASE_DIR / "sec_data"}
SEC_LIMIT_MB = 500  # default storage limit for sec_data/
EMBED_MODEL = "nomic-embed-text"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
BATCH_SIZE = 64


class NomicEmbeddings(OllamaEmbeddings):
    """nomic-embed-text retrieves better when text is labelled as document or query."""

    def embed_documents(self, texts):
        return super().embed_documents([f"search_document: {t}" for t in texts])

    def embed_query(self, text):
        return super().embed_documents([f"search_query: {text}"])[0]


def get_embeddings():
    return NomicEmbeddings(model=EMBED_MODEL)


def open_db(library):
    return Chroma(collection_name=library, persist_directory=str(CHROMA_PATH),
                  embedding_function=get_embeddings())


# ---------- readers: each returns a list of (location, text) ----------

def read_pdf(path):
    return [(f"page {n}", page.extract_text() or "")
            for n, page in enumerate(PdfReader(path).pages, 1)]


def shape_text(shapes):
    for shape in shapes:
        if shape.shape_type == 6:  # group of shapes
            yield from shape_text(shape.shapes)
        elif shape.has_text_frame:
            yield shape.text_frame.text
        elif getattr(shape, "has_table", False) and shape.has_table:
            for row in shape.table.rows:
                yield " | ".join(cell.text for cell in row.cells)


def read_pptx(path):
    sections = []
    for n, slide in enumerate(Presentation(path).slides, 1):
        parts = list(shape_text(slide.shapes))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            parts.append(slide.notes_slide.notes_text_frame.text)
        sections.append((f"slide {n}", "\n".join(parts)))
    return sections


def read_docx(path):
    doc = WordDocument(path)
    parts = []
    for block in doc.iter_inner_content():  # paragraphs and tables, in order
        if hasattr(block, "rows"):
            parts += [" | ".join(c.text for c in row.cells) for row in block.rows]
        else:
            parts.append(block.text)
    return [("document", "\n".join(parts))]


def read_text(path):
    return [("document", Path(path).read_text(encoding="utf-8", errors="ignore"))]


def find_libreoffice():
    for name in ("soffice", "libreoffice",
                 r"C:\Program Files\LibreOffice\program\soffice.exe",
                 "/Applications/LibreOffice.app/Contents/MacOS/soffice"):
        if shutil.which(name):
            return shutil.which(name)
    return None


def read_legacy(path):
    """Old .ppt / .doc files: convert with LibreOffice, then read the result."""
    office = find_libreoffice()
    if not office:
        new_ext = path.suffix + "x"
        raise RuntimeError(f"save it as {new_ext}, or install LibreOffice")
    target = "pptx" if path.suffix.lower() == ".ppt" else "docx"
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([office, "--headless", "--convert-to", target, "--outdir", tmp, str(path)],
                       check=True, capture_output=True, timeout=180)
        return READERS[f".{target}"](Path(tmp) / f"{path.stem}.{target}")


READERS = {
    ".pdf": read_pdf,
    ".pptx": read_pptx,
    ".docx": read_docx,
    ".txt": read_text,
    ".md": read_text,
    ".ppt": read_legacy,
    ".doc": read_legacy,
}


def data_files(library):
    folder = LIBRARIES[library]
    folder.mkdir(exist_ok=True)
    return sorted(p for p in folder.rglob("*")
                  if p.is_file() and not p.name.startswith((".", "~$")))


def file_name(library, path):
    return path.relative_to(LIBRARIES[library]).as_posix()


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_path(library):
    return CHROMA_PATH / f"{library}_files.json"


def read_manifest(library):
    """What is fully indexed: {file name: {"hash", "size", "ids"}}."""
    try:
        return json.loads(manifest_path(library).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_manifest(library, manifest):
    CHROMA_PATH.mkdir(exist_ok=True)
    temp = manifest_path(library).with_suffix(".tmp")
    temp.write_text(json.dumps(manifest), encoding="utf-8")
    temp.replace(manifest_path(library))


def used_mb(library):
    return sum(path.stat().st_size for path in data_files(library)) / 1024 ** 2


def load_file(library, path):
    """Return the chunks of one file, or an empty list if it cannot be read."""
    name = file_name(library, path)
    reader = READERS.get(path.suffix.lower())
    if not reader:
        print(f"  skipped {name}: unsupported file type")
        return []
    try:
        sections = [(loc, text) for loc, text in reader(path) if text.strip()]
    except Exception as error:  # one bad file should not stop the rest
        print(f"  skipped {name}: {error}")
        return []
    if not sections:
        print(f"  skipped {name}: no text found (scanned or image-only file?)")
        return []
    documents = [Document(page_content=text, metadata={"source": name, "location": loc})
                 for loc, text in sections]
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(documents)


def sync_library(library, limit_mb=None):
    """Make the index match the folder. Returns True if anything changed."""
    print(f"{LIBRARIES[library].name}/:")
    manifest = read_manifest(library)
    files = {file_name(library, p): p for p in data_files(library)}
    hashes = {name: file_hash(path) for name, path in files.items()}
    keep = {n: e for n, e in manifest.items() if hashes.get(n) == e["hash"]}
    todo = [n for n in files if n not in keep]
    db = open_db(library)

    # Stale chunks: removed or changed files, and anything left by an interrupted load.
    wanted = {i for entry in keep.values() for i in entry["ids"]}
    stale = [i for i in db.get(include=[])["ids"] if i not in wanted]
    if todo:
        get_embeddings().embed_query("test")  # fail here, before changing anything
    for start in range(0, len(stale), 1000):
        db.delete(ids=stale[start:start + 1000])
    for name in manifest:
        if name not in files:
            print(f"  dropped {name}")
    write_manifest(library, keep)

    number = max((chunk_number(i) for i in wanted), default=0)
    used = sum(entry["size"] for entry in keep.values())
    added = 0
    for name in todo:
        size = files[name].stat().st_size
        if limit_mb is not None and used + size > limit_mb * 1024 ** 2:
            print(f"  NOT loaded {name}: over the {limit_mb} MB limit (see /storage)")
            continue
        chunks = load_file(library, files[name])
        if not chunks:
            continue
        for chunk in chunks:
            number += 1
            meta = chunk.metadata
            meta["id"] = f"{meta['source']} ({meta['location']}) #{number}"
        print(f"  reading {name}: {len(chunks)} chunks")
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start:start + BATCH_SIZE]
            db.add_documents(batch, ids=[c.metadata["id"] for c in batch])
            print(f"    {start + len(batch)}/{len(chunks)}", end="\r", flush=True)
        keep[name] = {"hash": hashes[name], "size": size, "ids": [c.metadata["id"] for c in chunks]}
        write_manifest(library, keep)  # saved per file, so finished books are not redone
        used += size
        added += 1

    total = sum(len(entry["ids"]) for entry in keep.values())
    print(f"  {added} added or updated, {len(keep) - added} unchanged, {total} chunks indexed")
    return bool(added or stale)


def chunk_number(chunk_id):
    return int(chunk_id.rsplit("#", 1)[1])


def chunk_label(doc):
    meta = doc.metadata
    return f"Chunk #{chunk_number(meta['id'])} | {meta['source']} | {meta['location']}"


def all_chunk_ids(library):
    """Every chunk id, in file and document order."""
    return sorted(open_db(library).get(include=[])["ids"], key=chunk_number)


def get_chunks(library, ids):
    found = {d.metadata["id"]: d for d in open_db(library).get_by_ids(ids)} if ids else {}
    return [found[i] for i in ids if i in found]


def search(library, query, k):
    """The k chunks closest in meaning to the query.

    Every chunk is compared (exact search). Chroma's approximate index can return
    nothing after many chunks have been removed, and exact search is quick enough
    for a few books.
    """
    stored = open_db(library).get(include=["embeddings"])
    ids = stored["ids"]
    if not ids:
        return []
    matrix = np.array(stored["embeddings"], dtype=np.float32)
    target = np.array(get_embeddings().embed_query(query), dtype=np.float32)
    scores = matrix @ target / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(target) + 1e-9)
    return get_chunks(library, [ids[i] for i in np.argsort(-scores)[:k]])


def clear_index(library):
    open_db(library).delete_collection()
    manifest_path(library).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Clear both indexes (files are kept).")
    args = parser.parse_args()
    for library in LIBRARIES:
        if args.reset:
            clear_index(library)
            print(f"{library} index cleared.")
        else:
            sync_library(library, SEC_LIMIT_MB if library == "security" else None)


if __name__ == "__main__":
    main()
