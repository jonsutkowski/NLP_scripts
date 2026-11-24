#!/usr/bin/env python3
"""Adversarial Contradiction Auditor for Gemini Notebook using notebooklm-py.

Audits a list of postulates in postulates.txt against an existing Gemini Notebook
corpus using isolated single-turn adversarial queries, a mandatory second-pass
synonym/mechanism probe whenever Pass 1 returns NO_CONTRADICTIONS_FOUND, citation
passage resolution, incremental JSONL checkpointing, and Markdown reporting.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import random
import re
from typing import Any

from notebooklm import NotebookLMClient, resolve_chat_reference_passage

UUID_REGEX = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)

MIN_DELAY_SECONDS = 3.0
MAX_DELAY_SECONDS = 7.0
MAX_RETRIES = 3
INITIAL_BACKOFF_SECONDS = 2.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("contradiction_auditor")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit postulates against a Gemini Notebook corpus for contradictions "
            "using two-pass adversarial RAG probing."
        )
    )
    parser.add_argument(
        "--notebook",
        required=True,
        help="Gemini Notebook URL (https://notebooklm.google.com/notebook/<uuid>) or raw UUID.",
    )
    parser.add_argument(
        "--postulates",
        default="postulates.txt",
        help="Path to input postulates text file (default: postulates.txt).",
    )
    parser.add_argument(
        "--output",
        default="contradiction_audit_report.md",
        help="Path to compiled Markdown audit report (default: contradiction_audit_report.md).",
    )
    parser.add_argument(
        "--checkpoint",
        default="audit_checkpoint.jsonl",
        help="Path to JSONL checkpoint/resume file (default: audit_checkpoint.jsonl).",
    )
    parser.add_argument(
        "--storage",
        default=None,
        help="Optional path to Playwright storage_state.json (defaults to NotebookLMClient.from_storage()).",
    )
    return parser.parse_args()


def extract_notebook_id(notebook_arg: str) -> str:
    """Extract the UUID from a Gemini Notebook URL or raw UUID string."""
    match = UUID_REGEX.search(notebook_arg.strip())
    if not match:
        raise ValueError(
            f"Could not extract a valid UUID from --notebook value: {notebook_arg!r}"
        )
    return match.group(0).lower()


def parse_postulates(postulates_path: Path) -> list[dict[str, str]]:
    """Parse blank-line-delimited postulates without headers or metadata."""
    if not postulates_path.is_file():
        raise FileNotFoundError(f"Postulates file not found: {postulates_path}")

    raw_text = postulates_path.read_text(encoding="utf-8")
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise ValueError(f"Postulates file is empty: {postulates_path}")

    blocks = re.split(r"\n\s*\n", normalized)
    postulates: list[dict[str, str]] = []
    for block in blocks:
        cleaned = block.strip()
        if not cleaned:
            continue
        postulate_id = f"P-{len(postulates) + 1:03d}"
        postulates.append(
            {
                "postulate_id": postulate_id,
                "postulate_text": cleaned,
            }
        )

    if not postulates:
        raise ValueError(f"No valid postulate blocks found in: {postulates_path}")

    return postulates


def load_checkpoint(checkpoint_path: Path) -> dict[str, dict[str, Any]]:
    """Load existing checkpoint records keyed by postulate_id."""
    records: dict[str, dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return records

    with checkpoint_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Corrupted JSON on line {line_num} of {checkpoint_path}: {exc}"
                ) from exc
            postulate_id = record.get("postulate_id")
            if postulate_id:
                records[postulate_id] = record

    return records


def append_checkpoint(checkpoint_path: Path, record: dict[str, Any]) -> None:
    """Atomically append a single completed postulate record to the JSONL file."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def build_pass1_prompt(postulate_text: str) -> str:
    """Construct the Pass 1 direct adversarial audit prompt."""
    return (
        "You are conducting a strict, adversarial literature audit against the uploaded sources.\n\n"
        f"POSTULATE TO AUDIT:\n\"\"\"\n{postulate_text}\n\"\"\"\n\n"
        "INSTRUCTIONS:\n"
        "1. Rely strictly and exclusively on the uploaded sources in this notebook. Do not use outside knowledge.\n"
        "2. Search specifically for counter-evidence that contradicts, limits, or qualifies the postulate—including "
        "negative or neutral trial outcomes, subgroup exceptions or contraindications, hardware/device/software "
        "version differences, complications or safety risks, statistical qualifications, and dissenting conclusions.\n"
        "3. Return EVERY relevant contradicting or qualifying passage as an exact VERBATIM quotation with inline "
        "citations ([1], [2], etc.), followed immediately by a concise explanation of how that passage contradicts "
        "or qualifies the postulate.\n"
        "4. If—and only if—zero contradicting, qualifying, or exception-showing passages exist anywhere in the "
        "uploaded sources, output the exact string NO_CONTRADICTIONS_FOUND and nothing else."
    )


def build_pass2_synonym_prompt(postulate_text: str) -> str:
    """Construct the Pass 2 synonym and opposing-mechanism probe prompt."""
    return (
        "You are conducting a deep secondary adversarial literature audit using terminology expansion "
        "against the uploaded sources.\n\n"
        f"POSTULATE TO AUDIT:\n\"\"\"\n{postulate_text}\n\"\"\"\n\n"
        "INSTRUCTIONS:\n"
        "1. Rely strictly and exclusively on the uploaded sources in this notebook. Do not use outside knowledge.\n"
        "2. First, internally expand every key concept, intervention, device/technology, condition, endpoint, and "
        "outcome in the postulate into technical and clinical synonyms, alternate phrasings, standard abbreviations, "
        "brand/generic equivalents, and opposing physiological or technical mechanisms.\n"
        "3. Using those expanded terms and opposing mechanisms, search the uploaded corpus again for ANY passages "
        "that contradict, qualify, limit, or demonstrate exceptions, negative/neutral outcomes, complications, or "
        "subgroup differences relative to the claim.\n"
        "4. Return EVERY relevant passage found as an exact VERBATIM quotation with inline citations ([1], [2], etc.), "
        "followed immediately by a concise explanation of how it contradicts or qualifies the postulate.\n"
        "5. If zero contradicting or qualifying passages exist even after synonym and mechanism expansion, output "
        "the exact string NO_CONTRADICTIONS_FOUND and nothing else."
    )


async def sleep_jittered() -> None:
    """Sleep for a randomized 3.0–7.0s interval between API calls."""
    delay = random.uniform(MIN_DELAY_SECONDS, MAX_DELAY_SECONDS)
    logger.debug("Sleeping %.2fs before next API call...", delay)
    await asyncio.sleep(delay)


async def ask_with_backoff(
    client: NotebookLMClient,
    notebook_id: str,
    prompt: str,
    max_retries: int = MAX_RETRIES,
) -> Any:
    """Execute client.chat.ask in a fresh thread with exponential backoff on transient errors."""
    for attempt in range(max_retries + 1):
        try:
            # Never pass conversation_id so every query executes in an isolated thread.
            return await client.chat.ask(notebook_id, prompt)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            if attempt >= max_retries:
                logger.error(
                    "chat.ask failed after %d retries: %s", max_retries, exc
                )
                raise
            backoff = INITIAL_BACKOFF_SECONDS * (2**attempt) + random.uniform(0.5, 1.5)
            logger.warning(
                "Transient error during chat.ask (attempt %d/%d): %s. Retrying in %.2fs...",
                attempt + 1,
                max_retries,
                exc,
                backoff,
            )
            await asyncio.sleep(backoff)

    raise RuntimeError("Unreachable retry state in ask_with_backoff")


async def resolve_citations(
    client: NotebookLMClient,
    notebook_id: str,
    ask_result: Any,
    source_map: dict[str, str],
) -> list[dict[str, Any]]:
    """Resolve AskResult.references to source titles and underlying passages."""
    resolved_list: list[dict[str, Any]] = []
    references = getattr(ask_result, "references", None) or []

    for idx, ref in enumerate(references, start=1):
        source_id = getattr(ref, "source_id", None) or "unknown"
        citation_number = getattr(ref, "citation_number", None)
        if citation_number is None:
            citation_number = idx

        source_title = source_map.get(source_id, f"Unknown Source ({source_id})")

        passage_text: str | None = None
        try:
            passage_text = await resolve_chat_reference_passage(client, notebook_id, ref)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to resolve passage for citation [%s] (source %s): %s",
                citation_number,
                source_id,
                exc,
            )

        if not passage_text:
            passage_text = getattr(ref, "cited_text", None) or "[Passage text unavailable]"

        resolved_list.append(
            {
                "citation_number": citation_number,
                "source_id": source_id,
                "source_title": source_title,
                "resolved_passage": passage_text.strip(),
            }
        )

    return resolved_list


def escape_md_cell(value: Any, preserve_breaks: bool = False) -> str:
    """Escape pipe characters and normalize newlines for clean Markdown table rendering."""
    text = str(value if value is not None else "")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    text = text.replace("|", "\\|")
    if preserve_breaks:
        text = text.replace("\n", "<br>")
    else:
        text = re.sub(r"\s*\n\s*", " ", text)
    return text if text else "—"


def sort_key_postulate_id(postulate_id: str) -> tuple[int, str]:
    """Sort postulate IDs numerically (P-001, P-002, ..., P-100) with lexical fallback."""
    match = re.search(r"(\d+)$", postulate_id)
    if match:
        return (int(match.group(1)), postulate_id)
    return (10**9, postulate_id)


def compile_markdown_report(
    records_by_id: dict[str, dict[str, Any]],
    output_path: Path,
    notebook_title: str,
    notebook_id: str,
    source_count: int,
) -> None:
    """Compile all checkpoint records into a structured Markdown audit report."""
    sorted_records = [
        records_by_id[pid]
        for pid in sorted(records_by_id.keys(), key=sort_key_postulate_id)
    ]

    total_audited = len(sorted_records)
    pass1_resolved = sum(
        1 for r in sorted_records if r.get("status") == "CONTRADICTIONS_FOUND_PASS_1"
    )
    pass2_resolved = sum(
        1 for r in sorted_records if r.get("status") == "CONTRADICTIONS_FOUND_PASS_2"
    )
    none_found = sum(
        1 for r in sorted_records if r.get("status") == "NO_CONTRADICTIONS_FOUND"
    )
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines: list[str] = [
        "# Gemini Notebook Adversarial Contradiction Audit Report",
        "",
        "## Audit Metadata",
        "",
        f"- **Notebook Title:** {notebook_title}",
        f"- **Notebook ID:** `{notebook_id}`",
        f"- **Report Generated:** {timestamp_utc}",
        f"- **Corpus Source Count:** {source_count}",
        f"- **Total Postulates Audited:** {total_audited}",
        f"- **Resolved in Pass 1 (Direct Audit):** {pass1_resolved}",
        f"- **Resolved in Pass 2 (Synonym & Mechanism Probe):** {pass2_resolved}",
        f"- **No Contradictions Found:** {none_found}",
        "",
        "## Master Summary Table",
        "",
        "| Postulate ID | Final Status | Pass Triggered | Citations Found | Source Titles Cited |",
        "| :--- | :--- | :--- | :---: | :--- |",
    ]

    for rec in sorted_records:
        pid = rec["postulate_id"]
        status = rec["status"]
        p1 = rec.get("pass_1") or {}
        p2 = rec.get("pass_2")

        p1_cites = p1.get("citations") or []
        p2_cites = (p2.get("citations") or []) if isinstance(p2, dict) else []
        all_cites = p1_cites + p2_cites

        pass_triggered = (
            "Pass 1 + Pass 2 (Synonym Probe)" if p2 is not None else "Pass 1 Only"
        )
        citation_count = len(all_cites)

        seen_titles: list[str] = []
        for cite in all_cites:
            title = cite.get("source_title", "Unknown Source")
            if title not in seen_titles:
                seen_titles.append(title)
        titles_str = "; ".join(seen_titles) if seen_titles else "—"

        lines.append(
            f"| {escape_md_cell(pid)} "
            f"| `{escape_md_cell(status)}` "
            f"| {escape_md_cell(pass_triggered)} "
            f"| {citation_count} "
            f"| {escape_md_cell(titles_str)} |"
        )

    lines.extend(["", "## Detailed Postulate Sections", ""])

    for rec in sorted_records:
        pid = rec["postulate_id"]
        ptext = rec["postulate_text"]
        status = rec["status"]
        p1 = rec.get("pass_1") or {}
        p2 = rec.get("pass_2")

        quoted_postulate = "\n".join(f"> {line}" for line in ptext.splitlines())

        lines.extend(
            [
                f"### {pid} — `{status}`",
                "",
                "**Verbatim Postulate:**",
                "",
                quoted_postulate,
                "",
                "**Pass 1 Findings (Direct Adversarial Audit):**",
                "",
                p1.get("answer") or "_No response recorded._",
                "",
            ]
        )

        if isinstance(p2, dict):
            lines.extend(
                [
                    "**Pass 2 Findings (Synonym & Mechanism Probe):**",
                    "",
                    p2.get("answer") or "_No response recorded._",
                    "",
                ]
            )

        p1_cites = p1.get("citations") or []
        p2_cites = (p2.get("citations") or []) if isinstance(p2, dict) else []

        lines.append("**Resolved Citations:**")
        lines.append("")
        if not p1_cites and not p2_cites:
            lines.append("_No source citations returned for this postulate._")
            lines.append("")
        else:
            lines.extend(
                [
                    "| Citation # | Pass | Source Title | Source ID | Resolved Source Passage |",
                    "| :---: | :---: | :--- | :--- | :--- |",
                ]
            )
            for pass_label, cite_list in (("Pass 1", p1_cites), ("Pass 2", p2_cites)):
                for cite in cite_list:
                    c_num = cite.get("citation_number", "—")
                    s_title = cite.get("source_title", "Unknown Source")
                    s_id = cite.get("source_id", "unknown")
                    passage = cite.get("resolved_passage", "[Passage text unavailable]")
                    lines.append(
                        f"| [{escape_md_cell(c_num)}] "
                        f"| {pass_label} "
                        f"| {escape_md_cell(s_title)} "
                        f"| `{escape_md_cell(s_id)}` "
                        f"| {escape_md_cell(passage, preserve_breaks=True)} |"
                    )
            lines.append("")

        lines.extend(["---", ""])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


async def run_audit(args: argparse.Namespace) -> None:
    notebook_id = extract_notebook_id(args.notebook)
    postulates_path = Path(args.postulates)
    checkpoint_path = Path(args.checkpoint)
    output_path = Path(args.output)

    postulates = parse_postulates(postulates_path)
    checkpoint_records = load_checkpoint(checkpoint_path)

    pending_postulates = [
        p for p in postulates if p["postulate_id"] not in checkpoint_records
    ]
    logger.info(
        "Loaded %d postulates (%d already completed in checkpoint, %d remaining).",
        len(postulates),
        len(checkpoint_records),
        len(pending_postulates),
    )

    client_cm = (
        NotebookLMClient.from_storage(path=args.storage)
        if args.storage
        else NotebookLMClient.from_storage()
    )

    async with client_cm as client:
        notebook = await client.notebooks.get(notebook_id)
        notebook_title = getattr(notebook, "title", None) or f"Notebook {notebook_id}"

        sources = await client.sources.list(notebook_id)
        source_map: dict[str, str] = {
            src.id: (getattr(src, "title", None) or f"Untitled Source ({src.id})")
            for src in sources
        }
        logger.info(
            "Connected to notebook %r (%s) with %d sources.",
            notebook_title,
            notebook_id,
            len(source_map),
        )

        api_call_made = False

        for idx, item in enumerate(pending_postulates, start=1):
            pid = item["postulate_id"]
            ptext = item["postulate_text"]
            logger.info(
                "Auditing %s (%d/%d pending)...", pid, idx, len(pending_postulates)
            )

            # Pass 1: Direct Adversarial Audit (isolated thread)
            if api_call_made:
                await sleep_jittered()
            pass1_prompt = build_pass1_prompt(ptext)
            pass1_result = await ask_with_backoff(client, notebook_id, pass1_prompt)
            api_call_made = True

            pass1_answer = (getattr(pass1_result, "answer", None) or "").strip()
            pass1_citations = await resolve_citations(
                client, notebook_id, pass1_result, source_map
            )
            pass1_payload = {
                "answer": pass1_answer,
                "citations": pass1_citations,
            }

            if "NO_CONTRADICTIONS_FOUND" not in pass1_answer.upper():
                status = "CONTRADICTIONS_FOUND_PASS_1"
                pass2_payload = None
                logger.info(
                    "[%s] Contradictions/qualifications found in Pass 1 (%d citations).",
                    pid,
                    len(pass1_citations),
                )
            else:
                # Pass 2: Mandatory Synonym & Mechanism Probe (brand-new isolated thread)
                logger.info(
                    "[%s] Pass 1 returned NO_CONTRADICTIONS_FOUND. Running Pass 2 synonym probe...",
                    pid,
                )
                await sleep_jittered()
                pass2_prompt = build_pass2_synonym_prompt(ptext)
                pass2_result = await ask_with_backoff(client, notebook_id, pass2_prompt)
                api_call_made = True

                pass2_answer = (getattr(pass2_result, "answer", None) or "").strip()
                pass2_citations = await resolve_citations(
                    client, notebook_id, pass2_result, source_map
                )
                pass2_payload = {
                    "answer": pass2_answer,
                    "citations": pass2_citations,
                }

                if "NO_CONTRADICTIONS_FOUND" not in pass2_answer.upper():
                    status = "CONTRADICTIONS_FOUND_PASS_2"
                    logger.info(
                        "[%s] Contradictions/qualifications found in Pass 2 (%d citations).",
                        pid,
                        len(pass2_citations),
                    )
                else:
                    status = "NO_CONTRADICTIONS_FOUND"
                    logger.info(
                        "[%s] Confirmed NO_CONTRADICTIONS_FOUND after Pass 2.", pid
                    )

            record = {
                "postulate_id": pid,
                "postulate_text": ptext,
                "status": status,
                "pass_1": pass1_payload,
                "pass_2": pass2_payload,
            }
            append_checkpoint(checkpoint_path, record)
            checkpoint_records[pid] = record

    final_records = load_checkpoint(checkpoint_path)
    compile_markdown_report(
        records_by_id=final_records,
        output_path=output_path,
        notebook_title=notebook_title,
        notebook_id=notebook_id,
        source_count=len(source_map),
    )
    logger.info("Audit complete. Compiled Markdown report written to: %s", output_path)


def main() -> None:
    args = parse_args()
    asyncio.run(run_audit(args))


if __name__ == "__main__":
    main()