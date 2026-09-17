#!/usr/bin/env python3
"""
find_contradictions.py

Scans a corpus of text files for chunks that potentially contradict a
single "postulate" statement, and writes a spreadsheet (CSV) recording,
for every chunk, the result of each pipeline element applied to it.

------------------------------------------------------------------------
REQUIRED INSTALLS (run once):

    pip install torch transformers sentence-transformers nltk numpy

Models used (downloaded automatically from Hugging Face on first run,
so the machine needs internet access the first time it's executed):

    - Embedding model       : NeuML/pubmedbert-base-embeddings
    - NLI model (deberta)   : cross-encoder/nli-deberta-v3-small
    - NLI model (medberta)  : pritamdeka/PubMedBERT-MNLI-MedNLI

NOTE: These models require HuggingFace transformers library and cannot
be run via Ollama (which only supports GGUF causal/chat models).
------------------------------------------------------------------------

EXPECTED FOLDER LAYOUT (relative to this script):

    ./corpus/               <- subfolder containing *.txt source files
    ./parameters.txt        <- key=value parameter file (see below)

parameters.txt format (simple key=value, one per line, '#' for comments):

    CHUNK_SIZE=5
    CONTEXT_RADIUS=1
    POSTULATE=The treatment reduces mortality in all patient groups.
    VECTOR_FILTER_AUTHORITY=False
    NLI_FILTER_AUTHORITY=False

OUTPUT:

    ./output.csv             <- chunk_sheet with headers, one row per chunk
"""

import os
import sys
import csv
import glob

import numpy as np
import time
from functools import wraps

# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

CORPUS_DIR = "corpus"
PARAMETERS_FILE = "parameters.txt"
OUTPUT_FILE = "output.csv"

EMBEDDING_MODEL_NAME = "NeuML/pubmedbert-base-embeddings"
NLI_DEBERTA_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
NLI_MEDBERTA_MODEL_NAME = "pritamdeka/PubMedBERT-MNLI-MedNLI"

# Max tokens allowed for a single NLI (premise, hypothesis) pair before
# we bail out and record "N/A, token limit exceeded" per the spec.
NLI_MAX_TOKENS = 512

# NLI label order for cross-encoder/nli-deberta-v3-small (per the
# sentence-transformers model card / examples).
NLI_LABELS = ["contradiction", "entailment", "neutral"]

# NLI label order for pritamdeka/PubMedBERT-MNLI-MedNLI
# (standard MNLI/MedNLI: entailment, neutral, contradiction)
MEDBERTA_NLI_LABELS = ["entailment", "neutral", "contradiction"]

CHUNK_SHEET_HEADER = [
    "source_file",
    "chunk",
    "chunk_with_context",
    "vector_similarity",
    "nli_deberta_forward_entailment_prob",
    "nli_deberta_forward_neutral_prob",
    "nli_deberta_forward_contradiction_prob",
    "nli_deberta_forward_predicted_label",
    "nli_deberta_reverse_entailment_prob",
    "nli_deberta_reverse_neutral_prob",
    "nli_deberta_reverse_contradiction_prob",
    "nli_deberta_reverse_predicted_label",
    "nli_medberta_entailment_prob",
    "nli_medberta_neutral_prob",
    "nli_medberta_contradiction_prob",
    "nli_medberta_predicted_label",
]


# ---------------------------------------------------------------------
# 1. Load parameters
# ---------------------------------------------------------------------

def load_parameters(path=PARAMETERS_FILE):
    """Parse a simple key=value parameters file into a dict with the
    correct types."""
    if not os.path.isfile(path):
        sys.exit(f"ERROR: parameters file not found: {path}")

    raw = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                sys.exit(
                    f"ERROR: {path} line {line_num} is not in key=value "
                    f"format: {line!r}"
                )
            key, _, value = line.partition("=")
            raw[key.strip()] = value.strip()

    required = [
        "CHUNK_SIZE",
        "CONTEXT_RADIUS",
        "POSTULATE",
        "VECTOR_FILTER_AUTHORITY",
        "NLI_FILTER_AUTHORITY",
    ]
    missing = [k for k in required if k not in raw]
    if missing:
        sys.exit(f"ERROR: {path} is missing required keys: {missing}")

    def parse_bool(s):
        return s.strip().lower() in ("true", "1", "yes")

    params = {
        "CHUNK_SIZE": int(raw["CHUNK_SIZE"]),
        "CONTEXT_RADIUS": int(raw["CONTEXT_RADIUS"]),
        "POSTULATE": raw["POSTULATE"],
        "VECTOR_FILTER_AUTHORITY": parse_bool(raw["VECTOR_FILTER_AUTHORITY"]),
        "NLI_FILTER_AUTHORITY": parse_bool(raw["NLI_FILTER_AUTHORITY"]),
    }
    return params

# ---------------------------------------------------------------------
# 1a. define function to print out runtimes
# ---------------------------------------------------------------------

def time_it(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()  # Highly accurate timer
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        
        # Calculate execution time
        execution_time = end_time - start_time
        
        # Format the output beautifully
        if execution_time < 0.001:
            print(f"⏱️  [{func.__name__}] took: {execution_time * 1_000_000:.2f} μs")
        elif execution_time < 1:
            print(f"⏱️  [{func.__name__}] took: {execution_time * 1000:.2f} ms")
        else:
            print(f"⏱️  [{func.__name__}] took: {execution_time:.4f} seconds")
            
        return result
    return wrapper



# ---------------------------------------------------------------------
# 2. Load corpus
# ---------------------------------------------------------------------

def load_corpus(corpus_dir=CORPUS_DIR):
    """Return {filename: full_text} for every *.txt file in corpus_dir."""
    paths = sorted(glob.glob(os.path.join(corpus_dir, "*.txt")))
    if not paths:
        sys.exit(f"ERROR: no .txt files found in corpus dir: {corpus_dir}")

    corpus = {}
    for path in paths:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            corpus[os.path.basename(path)] = f.read()
    return corpus


# ---------------------------------------------------------------------
# 3. Sentence splitting / chunking (nltk punkt)
# ---------------------------------------------------------------------

def ensure_punkt():
    """Make sure the punkt sentence tokenizer models are available."""
    import nltk

    for resource in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(
                f"tokenizers/{resource}"
                if resource == "punkt"
                else f"tokenizers/{resource}/english/"
            )
        except LookupError:
            try:
                nltk.download(resource, quiet=True)
            except Exception:
                # Older nltk versions don't have punkt_tab at all -- fine.
                pass


def split_into_sentence_chunks(text, chunk_size):
    """Split text into a list of chunk strings, each made of up to
    `chunk_size` consecutive sentences (nltk.tokenize.punkt)."""
    from nltk.tokenize import sent_tokenize

    sentences = sent_tokenize(text)
    chunks = []
    for i in range(0, len(sentences), chunk_size):
        group = sentences[i : i + chunk_size]
        chunks.append(" ".join(group))
    return chunks


def build_chunk_sheet(corpus, chunk_size, context_radius):
    """Build the initial chunk_sheet (list of rows) with columns:
        0: source_file
        1: chunk
        2: chunk_with_context
    Chunks never span across files, and context is only drawn from
    chunks within the same file.
    """
    chunk_sheet = []

    for filename, text in corpus.items():
        chunks = split_into_sentence_chunks(text, chunk_size)

        for i, chunk in enumerate(chunks):
            lo = max(0, i - context_radius)
            hi = min(len(chunks), i + context_radius + 1)
            chunk_with_context = " ".join(chunks[lo:hi])
            chunk_sheet.append([filename, chunk, chunk_with_context])

    return chunk_sheet


# ---------------------------------------------------------------------
# 4a. Pipeline element: func_vector_filter
# ---------------------------------------------------------------------

def _mean_pooling(model_output, attention_mask):
    """Mean-pool token embeddings using the attention mask (NOT the
    CLS token), per spec."""
    import torch

    token_embeddings = model_output[0]  # (batch, seq_len, hidden)
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    summed = torch.sum(token_embeddings * mask, dim=1)
    counted = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counted


def load_embedding_model(model_name=EMBEDDING_MODEL_NAME):
    import torch
    from transformers import AutoTokenizer, AutoModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    return tokenizer, model, device


def embed_text(text, tokenizer, model, device, max_length=512):
    """Return an L2-normalized, mean-pooled embedding vector (numpy,
    shape (hidden_dim,)) for a single piece of text."""
    import torch
    import torch.nn.functional as F

    encoded = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        model_output = model(**encoded)

    pooled = _mean_pooling(model_output, encoded["attention_mask"])
    normalized = F.normalize(pooled, p=2, dim=1)
    return normalized.squeeze(0).cpu().numpy()

@time_it
def func_vector_filter(chunk_sheet, header, postulate, filter_authority,
                        tokenizer, model, device):
    """Embed the postulate once, then loop through each chunk, embed
    it, and append the cosine similarity between chunk vector and
    postulate vector as a new column."""
    import torch
    import torch.nn.functional as F

    postulate_vec = embed_text(postulate, tokenizer, model, device)
    postulate_t = torch.tensor(postulate_vec).unsqueeze(0)

    new_sheet = []
    for row in chunk_sheet:
        chunk_text = row[1]  # embed the chunk itself (no surrounding context)
        chunk_vec = embed_text(chunk_text, tokenizer, model, device)
        chunk_t = torch.tensor(chunk_vec).unsqueeze(0)

        similarity = F.cosine_similarity(chunk_t, postulate_t).item()

        new_row = row + [similarity]
        new_sheet.append(new_row)

    new_header = header + ["vector_similarity"]

    # NOTE: per the spec, every pipeline element is currently an
    # all-pass filter regardless of filter_authority -- real thresholding
    # logic will be added once we understand how the filters behave.
    # `filter_authority` is accepted here (and would gate row removal)
    # so the signature is ready for that future logic.
    _ = filter_authority  # intentionally unused for now

    return new_sheet, new_header


# ---------------------------------------------------------------------
# 4b. Pipeline element: func_nli_cross_encoder (deberta)
# ---------------------------------------------------------------------

def load_nli_model_cross_encoder(model_name):
    """Load a cross-encoder NLI model (e.g., nli-deberta-v3-small)."""
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name)
    return model


def _softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    exp = np.exp(logits - np.max(logits))
    return exp / exp.sum()


def _nli_token_count(nli_model, premise, hypothesis):
    """Tokenize the (premise, hypothesis) pair without truncation to
    check whether it exceeds the model's token limit."""
    tokenizer = nli_model.tokenizer
    encoded = tokenizer(premise, hypothesis, truncation=False)
    return len(encoded["input_ids"])


def _nli_predict_probs_cross_encoder(nli_model, premise, hypothesis):
    """Return a numpy array of 3 probabilities in NLI_LABELS order
    (for cross-encoder models)."""
    try:
        scores = nli_model.predict(
            [(premise, hypothesis)], apply_softmax=True
        )[0]
        return np.asarray(scores, dtype=np.float64)
    except TypeError:
        # Older sentence-transformers versions may not support
        # apply_softmax as a kwarg -- fall back to manual softmax.
        raw = nli_model.predict([(premise, hypothesis)])[0]
        return _softmax(raw)

@time_it
def func_nli_cross_encoder(chunk_sheet, header, postulate, filter_authority,
                           nli_model, reverse_directionality=False):
    """Loop through each chunk and run Cross-Encoder NLI against the
    postulate. Appends four columns: entailment prob, neutral prob,
    contradiction prob, predicted label."""
    new_sheet = []

    for row in chunk_sheet:
        if not reverse_directionality:
            premise = row[1]  # chunk without context
            hypothesis = postulate
        else:
            premise = postulate
            hypothesis = row[1]

        token_count = _nli_token_count(nli_model, premise, hypothesis)

        if token_count > NLI_MAX_TOKENS:
            na = "N/A, token limit exceeded"
            new_row = row + [na, na, na, na]
        else:
            probs = _nli_predict_probs_cross_encoder(nli_model, premise, hypothesis)
            prob_by_label = dict(zip(NLI_LABELS, probs))

            predicted_label = NLI_LABELS[int(np.argmax(probs))]

            new_row = row + [
                prob_by_label["entailment"],
                prob_by_label["neutral"],
                prob_by_label["contradiction"],
                predicted_label,
            ]

        new_sheet.append(new_row)

    direction_suffix = "_reverse" if reverse_directionality else "_forward"
    new_header = header + [
        "nli_deberta" + direction_suffix + "_entailment_prob",
        "nli_deberta" + direction_suffix + "_neutral_prob",
        "nli_deberta" + direction_suffix + "_contradiction_prob",
        "nli_deberta" + direction_suffix + "_predicted_label",
    ]

    _ = filter_authority

    return new_sheet, new_header


# ---------------------------------------------------------------------
# 4c. Pipeline element: func_nli_sequence_classifier (PubMedBERT-MNLI)
# ---------------------------------------------------------------------

def load_nli_model_sequence_classifier(model_name):
    """Load a sequence classification NLI model (e.g., PubMedBERT-MNLI-MedNLI)."""
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    model.eval()
    return tokenizer, model, device


def _nli_predict_probs_sequence_classifier(tokenizer, model, device, premise,
                                          hypothesis, label_order):
    """Return a numpy array of probabilities (softmax) for a sequence
    classification NLI model."""
    import torch
    import torch.nn.functional as F
    
    # Format as "[CLS] premise [SEP] hypothesis"
    encoded = tokenizer(
        premise,
        hypothesis,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    ).to(device)
    
    with torch.no_grad():
        outputs = model(**encoded)
    
    logits = outputs.logits[0]
    probs = F.softmax(logits, dim=-1).cpu().numpy()
    return np.asarray(probs, dtype=np.float64)

@time_it
def func_nli_medberta(chunk_sheet, header, postulate, filter_authority,
                      tokenizer, model, device):
    """Loop through each chunk and run PubMedBERT-MNLI-MedNLI sequence
    classification NLI against the postulate. Appends four columns:
    entailment prob, neutral prob, contradiction prob, predicted label."""
    new_sheet = []

    for row in chunk_sheet:
        premise = row[1]  # chunk without context
        hypothesis = postulate

        token_count_encoded = tokenizer(
            premise, hypothesis, truncation=False, return_tensors="pt"
        )
        token_count = len(token_count_encoded["input_ids"][0])

        if token_count > NLI_MAX_TOKENS:
            na = "N/A, token limit exceeded"
            new_row = row + [na, na, na, na]
        else:
            probs = _nli_predict_probs_sequence_classifier(
                tokenizer, model, device, premise, hypothesis, MEDBERTA_NLI_LABELS
            )
            prob_by_label = dict(zip(MEDBERTA_NLI_LABELS, probs))
            predicted_label = MEDBERTA_NLI_LABELS[int(np.argmax(probs))]

            new_row = row + [
                prob_by_label["entailment"],
                prob_by_label["neutral"],
                prob_by_label["contradiction"],
                predicted_label,
            ]

        new_sheet.append(new_row)

    new_header = header + [
        "nli_medberta_entailment_prob",
        "nli_medberta_neutral_prob",
        "nli_medberta_contradiction_prob",
        "nli_medberta_predicted_label",
    ]

    _ = filter_authority

    return new_sheet, new_header


# ---------------------------------------------------------------------
# 5. Save output
# ---------------------------------------------------------------------

def save_chunk_sheet(chunk_sheet, header, path=OUTPUT_FILE):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(chunk_sheet)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    print("Loading parameters...")
    params = load_parameters()
    print(f"  CHUNK_SIZE={params['CHUNK_SIZE']}  "
          f"CONTEXT_RADIUS={params['CONTEXT_RADIUS']}")
    print(f"  POSTULATE={params['POSTULATE']!r}")
    print(f"  VECTOR_FILTER_AUTHORITY={params['VECTOR_FILTER_AUTHORITY']}  "
          f"NLI_FILTER_AUTHORITY={params['NLI_FILTER_AUTHORITY']}")

    print("Loading corpus...")
    corpus = load_corpus()
    print(f"  Loaded {len(corpus)} file(s): {list(corpus.keys())}")

    print("Ensuring nltk punkt tokenizer is available...")
    ensure_punkt()

    print("Splitting corpus into chunks...")
    chunk_sheet = build_chunk_sheet(
        corpus, params["CHUNK_SIZE"], params["CONTEXT_RADIUS"]
    )
    header = ["source_file", "chunk", "chunk_with_context"]
    print(f"  Built {len(chunk_sheet)} chunk(s).")

    print(f"Loading embedding model ({EMBEDDING_MODEL_NAME})...")
    embed_tokenizer, embed_model, device = load_embedding_model()
    print(f"  Using device: {device}")

    print("Running func_vector_filter...")
    chunk_sheet, header = func_vector_filter(
        chunk_sheet,
        header,
        params["POSTULATE"],
        params["VECTOR_FILTER_AUTHORITY"],
        embed_tokenizer,
        embed_model,
        device,
    )
    
    print(f"Loading Cross-Encoder NLI model ({NLI_DEBERTA_MODEL_NAME})...")
    nli_model_deberta = load_nli_model_cross_encoder(NLI_DEBERTA_MODEL_NAME)

    print("Running func_nli_cross_encoder (forward direction)...")
    chunk_sheet, header = func_nli_cross_encoder(
        chunk_sheet,
        header,
        params["POSTULATE"],
        params["NLI_FILTER_AUTHORITY"],
        nli_model_deberta,
        reverse_directionality=False,
    )

    print("Running func_nli_cross_encoder (reverse direction)...")
    chunk_sheet, header = func_nli_cross_encoder(
        chunk_sheet,
        header,
        params["POSTULATE"],
        params["NLI_FILTER_AUTHORITY"],
        nli_model_deberta,
        reverse_directionality=True,
    )

    print(f"Loading PubMedBERT-MNLI-MedNLI model ({NLI_MEDBERTA_MODEL_NAME})...")
    nli_tokenizer_medberta, nli_model_medberta, device_medberta = load_nli_model_sequence_classifier(
        NLI_MEDBERTA_MODEL_NAME
    )
    print(f"  Using device: {device_medberta}")

    print("Running func_nli_medberta...")
    chunk_sheet, header = func_nli_medberta(
        chunk_sheet,
        header,
        params["POSTULATE"],
        params["NLI_FILTER_AUTHORITY"],
        nli_tokenizer_medberta,
        nli_model_medberta,
        device_medberta,
    )

    print(f"Saving results to {OUTPUT_FILE}...")
    save_chunk_sheet(chunk_sheet, header)
    print("Done.")


if __name__ == "__main__":
    main()
