"""Turn an AA-Briefcase deliverable into the text and image blocks a judge reads.

Runs where LibreOffice, FFmpeg, PyMuPDF, python-pptx and openpyxl are installed (the
Briefcase image of modal/agent_eval_app.py). Blocks use the OpenAI chat content format.
"""

from __future__ import annotations

import base64
import json
import subprocess
import tempfile
from pathlib import Path

import fitz
import openpyxl
from pptx import Presentation

MAX_TEXT_CHARS = 150_000
MAX_PAGES = 20
VIDEO_FRAMES = 8
TEXT_SUFFIXES = {".tex", ".srt", ".md", ".txt", ".csv", ".json", ".py"}


def _text(text: str) -> dict:
    return {"type": "text", "text": text[:MAX_TEXT_CHARS]}


def _png(data: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}}


def _pdf_blocks(path: Path) -> list[dict]:
    with fitz.open(path) as doc:
        pages = list(doc)[:MAX_PAGES]
        text = "\n\n".join(f"[page {i + 1}]\n{page.get_text()}" for i, page in enumerate(pages))
        images = [_png(page.get_pixmap(dpi=100).tobytes("png")) for page in pages]
        note = f"(first {MAX_PAGES} of {doc.page_count} pages)" if doc.page_count > MAX_PAGES else ""
    return [_text(f"PDF text {note}\n{text}"), *images]


def _pptx_blocks(path: Path) -> list[dict]:
    lines = []
    for i, slide in enumerate(Presentation(path).slides, 1):
        lines.append(f"[slide {i}]")
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                lines.append(shape.text_frame.text)
            if shape.has_table:
                lines += [" | ".join(cell.text for cell in row.cells) for row in shape.table.rows]
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            lines.append(f"(notes) {slide.notes_slide.notes_text_frame.text}")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, str(path)],
            check=True, capture_output=True, timeout=600,
        )
        rendered = _pdf_blocks(Path(tmp) / f"{path.stem}.pdf")[1:]
    return [_text("Slide text\n" + "\n".join(lines)), *rendered]


def _recalculated(path: Path, tmp: str) -> Path:
    """A LibreOffice-recalculated copy: openpyxl-written workbooks carry no cached formula values."""
    subprocess.run(
        ["soffice", "--headless", "--convert-to", "xlsx", "--outdir", tmp, str(path)],
        check=True, capture_output=True, timeout=600,
    )
    return Path(tmp) / path.name


def _xlsx_blocks(path: Path) -> list[dict]:
    formulas = openpyxl.load_workbook(path, data_only=False)
    with tempfile.TemporaryDirectory() as tmp:
        values = openpyxl.load_workbook(_recalculated(path, tmp), data_only=True)
    lines = []
    for sheet in formulas.worksheets:
        lines.append(f"[sheet {sheet.title}]")
        cached = values[sheet.title]
        for row in sheet.iter_rows():
            for cell in row:
                if cell.value is None:
                    continue
                value = cached[cell.coordinate].value
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    lines.append(f"{cell.coordinate}: {cell.value}  -> value {value!r}")
                else:
                    lines.append(f"{cell.coordinate}: {cell.value!r}")
    return [_text("Workbook cells (formulas with their recalculated values)\n" + "\n".join(lines))]


def _video_blocks(path: Path) -> list[dict]:
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        check=True, capture_output=True, text=True, timeout=120,
    ).stdout)
    duration = float(probe["format"].get("duration") or 0)
    streams = [
        {k: s.get(k) for k in ("codec_type", "codec_name", "width", "height", "duration")}
        for s in probe["streams"]
    ]
    frames = []
    for i in range(VIDEO_FRAMES):
        at = duration * (i + 0.5) / VIDEO_FRAMES
        frame = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{at:.2f}", "-i", str(path), "-frames:v", "1", "-f", "image2pipe",
             "-vcodec", "png", "-"],
            check=True, capture_output=True, timeout=120,
        ).stdout
        if frame:
            frames += [_text(f"frame at {at:.1f}s"), _png(frame)]
    return [_text(f"Video: {duration:.1f}s, streams {json.dumps(streams)}"), *frames]


def deliverable_blocks(path: Path) -> list[dict]:
    """A header naming the file, then its content; a parser note when it cannot be read."""
    header = _text(f"=== Submitted file: {path.name} ===")
    suffix = path.suffix.lower()
    try:
        if suffix in TEXT_SUFFIXES:
            return [header, _text(path.read_text(errors="replace"))]
        if suffix == ".pdf":
            return [header, *_pdf_blocks(path)]
        if suffix == ".pptx":
            return [header, *_pptx_blocks(path)]
        if suffix == ".xlsx":
            return [header, *_xlsx_blocks(path)]
        if suffix in {".mp4", ".mov", ".webm"}:
            return [header, *_video_blocks(path)]
    except Exception as exc:  # A corrupt deliverable is graded as unreadable, not a crash.
        return [header, _text(f"(parser note: {path.name} could not be read: {exc})")]
    return [header, _text(f"(parser note: {suffix or 'extensionless'} files are not rendered)")]
