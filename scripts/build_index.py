"""Step 5: turn the paper library into searchable passages (the knowledge base).

Put the PDFs in ~/Toxoplasma_Vickel/papers/ (named Author_Year_ShortTitle.pdf), then run:
    pip install pypdf sentence-transformers
    python scripts/build_index.py

Output: index/chunks.jsonl      one passage per line: id, paper, text
        index/embeddings.npy    one vector per passage (used to find matching passages)
Run it again whenever new papers are added; it rebuilds everything from scratch.
"""
import glob, json, os, re
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

PAPER_DIR = "papers"
OUT_DIR = "index"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # small open embedding model, runs locally
CHUNK_WORDS = 300                        # about 400 tokens per passage
OVERLAP_WORDS = 40                       # about 50 tokens shared between neighbouring passages


def pdf_text(path):
    text = " ".join((page.extract_text() or "") for page in PdfReader(path).pages)
    text = re.sub(r"-\s*\n\s*", "", text)            # join words split across lines
    text = re.sub(r"\s+", " ", text).strip()
    # Drop the reference list: it matches lots of searches but says nothing useful.
    cut = [m.start() for m in re.finditer(r"\b(References|REFERENCES|Bibliography)\b", text)]
    if cut and cut[-1] > len(text) * 0.5:
        text = text[:cut[-1]]
    return text


def chunks(words):
    step = CHUNK_WORDS - OVERLAP_WORDS
    for start in range(0, max(len(words) - OVERLAP_WORDS, 1), step):
        piece = words[start:start + CHUNK_WORDS]
        if len(piece) >= 50:                           # skip tiny leftovers
            yield " ".join(piece)


def main():
    files = sorted(glob.glob(os.path.join(PAPER_DIR, "*.pdf")))
    if not files:
        raise SystemExit(f"No PDFs found in {PAPER_DIR}/")
    os.makedirs(OUT_DIR, exist_ok=True)

    rows, skipped = [], []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        try:
            words = pdf_text(f).split()
        except Exception as e:
            skipped.append(f"{name} ({e})")
            continue
        if len(words) < 200:                          # scanned PDF with no text layer, or broken file
            skipped.append(f"{name} (only {len(words)} words of text)")
            continue
        for i, text in enumerate(chunks(words), 1):
            rows.append({"id": f"{name}#{i}", "paper": name, "text": text})
        print(f"{name}: {len(words)} words")

    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode([r["text"] for r in rows], normalize_embeddings=True,
                       batch_size=64, show_progress_bar=True)
    np.save(os.path.join(OUT_DIR, "embeddings.npy"), emb.astype(np.float32))
    with open(os.path.join(OUT_DIR, "chunks.jsonl"), "w", encoding="utf-8") as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n{len(files) - len(skipped)} papers -> {len(rows)} passages saved in {OUT_DIR}/")
    if skipped:
        print("Skipped (check these PDFs):\n  " + "\n  ".join(skipped))


if __name__ == "__main__":
    main()
