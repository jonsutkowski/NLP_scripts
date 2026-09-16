#!/usr/bin/env python3
"""
Convert all PDFs in ./input to plain text files using docling,
processing each PDF in page-range chunks so large documents
(e.g. a 5,000-page textbook) don't blow up memory or die mid-run.

Setup:
    pip install docling pypdf

Configuration:
    Edit parameters.txt (same folder as this script):
        MAX_NUM_PAGES=50

Usage:
    python pdf_to_text.py

Behavior:
    - Reads every .pdf file in ./input
    - Splits each PDF into page-range chunks of MAX_NUM_PAGES pages
    - Converts each chunk separately with docling (bounded memory use)
    - Saves each chunk's text to ./output/_chunks/<pdf_stem>/ as soon as
      it completes, so a crash partway through does not lose earlier work
    - On a re-run, chunks that already succeeded are skipped automatically
    - Once all chunks for a PDF are done, they are merged (in page order)
      into ./output/<pdf_stem>.txt
"""

import sys
from pathlib import Path

from pypdf import PdfReader
from docling.document_converter import DocumentConverter

PARAMETERS_FILE = Path("parameters.txt")
DEFAULT_MAX_NUM_PAGES = 50


def load_max_num_pages():
    """Read MAX_NUM_PAGES from parameters.txt. Falls back to a default if missing/invalid."""
    if not PARAMETERS_FILE.is_file():
        print(f"Warning: '{PARAMETERS_FILE}' not found. Using default MAX_NUM_PAGES={DEFAULT_MAX_NUM_PAGES}.")
        return DEFAULT_MAX_NUM_PAGES

    for line in PARAMETERS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.strip() == "MAX_NUM_PAGES":
            try:
                pages = int(value.strip())
                if pages > 0:
                    return pages
            except ValueError:
                pass
            print(f"Warning: invalid MAX_NUM_PAGES in '{PARAMETERS_FILE}'. "
                  f"Using default {DEFAULT_MAX_NUM_PAGES}.")
            return DEFAULT_MAX_NUM_PAGES

    print(f"Warning: MAX_NUM_PAGES not set in '{PARAMETERS_FILE}'. Using default {DEFAULT_MAX_NUM_PAGES}.")
    return DEFAULT_MAX_NUM_PAGES


def get_page_ranges(num_pages, chunk_size):
    """Return a list of (start, end) 1-indexed, inclusive page ranges."""
    ranges = []
    start = 1
    while start <= num_pages:
        end = min(start + chunk_size - 1, num_pages)
        ranges.append((start, end))
        start = end + 1
    return ranges


def convert_pdf(pdf_path, chunk_size, chunks_dir, converter):
    """Convert one PDF in page-range chunks, skipping chunks already done."""
    try:
        num_pages = len(PdfReader(str(pdf_path)).pages)
    except Exception as e:
        print(f"  !! Could not read page count for {pdf_path.name}: {e}", file=sys.stderr)
        return False

    ranges = get_page_ranges(num_pages, chunk_size)
    pdf_chunks_dir = chunks_dir / pdf_path.stem
    pdf_chunks_dir.mkdir(parents=True, exist_ok=True)

    print(f"  {num_pages} page(s) -> {len(ranges)} chunk(s) of up to {chunk_size} pages")

    all_ok = True
    for start, end in ranges:
        chunk_file = pdf_chunks_dir / f"pages_{start:05d}-{end:05d}.txt"

        if chunk_file.exists():
            print(f"    [skip] pages {start}-{end} already converted")
            continue

        try:
            print(f"    Converting pages {start}-{end}...")
            result = converter.convert(str(pdf_path), page_range=(start, end))
            text = result.document.export_to_text()
            chunk_file.write_text(text, encoding="utf-8")
            print(f"    -> saved {chunk_file.name}")
        except Exception as e:
            print(f"    !! Failed on pages {start}-{end}: {e}", file=sys.stderr)
            all_ok = False

    return all_ok


def merge_chunks(pdf_path, chunks_dir, output_dir):
    """Merge all chunk files for a PDF into one output text file, in page order."""
    pdf_chunks_dir = chunks_dir / pdf_path.stem
    chunk_files = sorted(pdf_chunks_dir.glob("pages_*.txt"))

    if not chunk_files:
        return False

    out_path = output_dir / f"{pdf_path.stem}.txt"
    with out_path.open("w", encoding="utf-8") as out_f:
        for i, chunk_file in enumerate(chunk_files):
            if i > 0:
                out_f.write("\n\n")
            out_f.write(chunk_file.read_text(encoding="utf-8"))

    print(f"  -> Merged {len(chunk_files)} chunk(s) into {out_path}")
    return True


def main():
    input_dir = Path("input")
    output_dir = Path("output")
    chunks_dir = output_dir / "_chunks"

    if not input_dir.is_dir():
        print(f"Error: '{input_dir}' folder not found. Create it and add PDFs.", file=sys.stderr)
        sys.exit(1)

    pdf_files = sorted(input_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in '{input_dir}'.")
        sys.exit(0)

    max_num_pages = load_max_num_pages()
    print(f"Chunk size (MAX_NUM_PAGES): {max_num_pages}")

    output_dir.mkdir(exist_ok=True)
    chunks_dir.mkdir(exist_ok=True)

    print("Loading docling converter...")
    converter = DocumentConverter()

    print(f"\nFound {len(pdf_files)} PDF(s).\n")

    successes, failures = 0, 0
    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")
        all_chunks_ok = convert_pdf(pdf_path, max_num_pages, chunks_dir, converter)

        if merge_chunks(pdf_path, chunks_dir, output_dir):
            if all_chunks_ok:
                successes += 1
            else:
                print(f"  Note: {pdf_path.name} merged, but some chunks failed and were skipped.")
                failures += 1
        else:
            print(f"  !! No chunks succeeded for {pdf_path.name}", file=sys.stderr)
            failures += 1
        print()

    print(f"Done. {successes} fully succeeded, {failures} had issues.")
    print(f"(Per-chunk text files are kept in '{chunks_dir}' for inspection/debugging.)")


if __name__ == "__main__":
    main()
