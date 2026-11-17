
import os
import io
import hmac
import subprocess
import tempfile
from pathlib import Path

import pymupdf
from docx import Document
from faster_whisper import WhisperModel

from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware


# ============================================================
# CONFIGURATION
# ============================================================

# Windows uses the installed Tesseract path.
# Linux/cloud deployment uses the "tesseract" command.
DEFAULT_TESSERACT = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.name == "nt"
    else "tesseract"
)

TESSERACT = os.getenv("TESSERACT_CMD", DEFAULT_TESSERACT)

# Set this environment variable before starting the service.
OCR_API_TOKEN = os.getenv("OCR_API_TOKEN")

MAX_FILE_SIZE = 20 * 1024 * 1024
MAX_AUDIO_SIZE = 100 * 1024 * 1024
MAX_PDF_PAGES = 30

LANGUAGES = {
    "tel": "tel",
    "hin": "hin",
    "san": "san",
    "eng": "eng",
    "tel+eng": "tel+eng",
    "hin+eng": "hin+eng",
    "san+eng": "san+eng",
}

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".txt",
    ".docx",
}

AUDIO_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".m4a",
    ".mp4",
    ".webm",
    ".ogg",
    ".flac",
}


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="VEDA BOOK AI",
    description="Document OCR and audio transcription service",
    version="5.0",
)

# Set ALLOWED_ORIGINS on your hosting platform to your actual
# Base44 application origin(s), separated by commas.
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


# ============================================================
# SECURITY
# ============================================================

def check_token(token: str | None):
    """Require a valid API token for protected endpoints."""

    if not OCR_API_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="API security token is not configured",
        )

    if not token or not hmac.compare_digest(token, OCR_API_TOKEN):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API token",
        )


# ============================================================
# OCR ENGINE
# ============================================================

def recognize_image(image_bytes: bytes, language: str) -> str:
    """Extract text from an image using Tesseract."""

    try:
        result = subprocess.run(
            [
                TESSERACT,
                "stdin",
                "stdout",
                "-l",
                language,
                "--psm",
                "3",
            ],
            input=image_bytes,
            capture_output=True,
            timeout=120,
        )

    except FileNotFoundError:
        raise RuntimeError(
            "Tesseract was not found. Check TESSERACT_CMD."
        )

    except subprocess.TimeoutExpired:
        raise RuntimeError("Image OCR timed out.")

    if result.returncode != 0:
        error = result.stderr.decode(
            "utf-8",
            errors="replace",
        )
        raise RuntimeError(f"Tesseract OCR failed: {error}")

    return result.stdout.decode(
        "utf-8",
        errors="replace",
    ).strip()


# ============================================================
# TEXT FILE READER
# ============================================================

def read_txt(content: bytes) -> str:
    """Read a text file using common encodings."""

    for encoding in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue

    raise ValueError("Unable to decode TXT file.")


# ============================================================
# WORD DOCUMENT READER
# ============================================================

def read_docx(content: bytes) -> str:
    """Extract paragraphs and tables from a DOCX document."""

    document = Document(io.BytesIO(content))
    sections = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if text:
            sections.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [
                cell.text.strip()
                for cell in row.cells
            ]

            sections.append(" | ".join(cells))

    return "\n\n".join(sections)


# ============================================================
# PDF READER
# ============================================================

def read_pdf(content: bytes, language: str) -> list:
    """Extract PDF text and OCR scanned pages."""

    try:
        document = pymupdf.open(
            stream=content,
            filetype="pdf",
        )
    except Exception as error:
        raise ValueError(f"Unable to open PDF: {error}")

    pages = []

    try:
        if document.page_count > MAX_PDF_PAGES:
            raise HTTPException(
                status_code=413,
                detail=f"PDF exceeds the {MAX_PDF_PAGES}-page limit.",
            )

        for index, page in enumerate(document):
            text = page.get_text().strip()

            # Scanned pages generally contain little or no
            # extractable text, so run OCR on those pages.
            if len(text) <= 30:
                pixmap = page.get_pixmap(
                    matrix=pymupdf.Matrix(2, 2),
                    alpha=False,
                )

                image_bytes = pixmap.tobytes("png")

                text = recognize_image(
                    image_bytes,
                    language,
                )

            pages.append({
                "page": index + 1,
                "text": text,
            })

    finally:
        document.close()

    return pages


# ============================================================
# WHISPER AUDIO ENGINE
# ============================================================

whisper_model = None


def get_whisper_model():
    """Load Faster-Whisper only when transcription is requested."""

    global whisper_model

    if whisper_model is None:
        whisper_model = WhisperModel(
            "base",
            device="cpu",
            compute_type="int8",
        )

    return whisper_model


# ============================================================
# HOME
# ============================================================

@app.get("/")
def home():
    return {
        "service": "VEDA BOOK AI",
        "version": "5.0",
        "status": "running",
        "supported_files": sorted(ALLOWED_EXTENSIONS),
        "supported_audio": sorted(AUDIO_EXTENSIONS),
        "features": [
            "PDF text extraction",
            "Scanned PDF OCR",
            "Image OCR",
            "TXT extraction",
            "DOCX extraction",
            "Audio transcription",
        ],
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():
    """Check whether Tesseract is available."""

    try:
        result = subprocess.run(
            [TESSERACT, "--list-langs"],
            capture_output=True,
            text=True,
            timeout=15,
        )

        if result.returncode != 0:
            raise RuntimeError(
                result.stderr or "Tesseract check failed."
            )

        languages = [
            line.strip()
            for line in result.stdout.splitlines()
            if line.strip() in {
                "eng",
                "tel",
                "hin",
                "san",
                "osd",
            }
        ]

        return {
            "status": "healthy",
            "tesseract": True,
            "languages": languages,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Health check failed: {error}",
        )


# ============================================================
# DOCUMENT PROCESSING / OCR
# ============================================================

@app.post("/ocr")
async def process_document(
    file: UploadFile = File(...),
    lang: str = "tel",
    x_api_key: str | None = Header(default=None),
):
    """Extract text from PDF, image, TXT, or DOCX files."""

    check_token(x_api_key)

    if lang not in LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported language.",
        )

    filename = file.filename or ""
    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format.",
        )

    content = await file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum file size is 20 MB.",
        )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Empty file.",
        )

    try:
        # PDF
        if extension == ".pdf":
            pages = read_pdf(
                content,
                LANGUAGES[lang],
            )

        # Images
        elif extension in {
            ".png",
            ".jpg",
            ".jpeg",
            ".tif",
            ".tiff",
            ".bmp",
        }:
            text = recognize_image(
                content,
                LANGUAGES[lang],
            )

            pages = [{
                "page": 1,
                "text": text,
            }]

        # TXT
        elif extension == ".txt":
            text = read_txt(content)

            pages = [{
                "page": 1,
                "text": text,
            }]

        # DOCX
        elif extension == ".docx":
            text = read_docx(content)

            pages = [{
                "page": 1,
                "text": text,
            }]

        combined_text = "\n\n".join(
            page["text"] for page in pages
        )

        return {
            "success": True,
            "service": "VEDA BOOK AI",
            "filename": filename,
            "file_type": extension,
            "language": lang,
            "pages_processed": len(pages),
            "characters_extracted": len(combined_text),
            "text": combined_text,
            "pages": pages,
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {error}",
        )

    finally:
        await file.close()


# ============================================================
# AUDIO TRANSCRIPTION
# ============================================================

@app.post("/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    x_api_key: str | None = Header(default=None),
):
    """Transcribe audio using Faster-Whisper."""

    check_token(x_api_key)

    filename = file.filename or "audio"
    extension = Path(filename).suffix.lower()

    if extension not in AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format.",
        )

    audio_bytes = await file.read(MAX_AUDIO_SIZE + 1)

    if not audio_bytes:
        raise HTTPException(
            status_code=400,
            detail="Audio file is empty.",
        )

    if len(audio_bytes) > MAX_AUDIO_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum audio size is 100 MB.",
        )

    temp_path = None

    try:
        # Save uploaded audio temporarily.
        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False,
        ) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = temp_file.name

        # Load the model.
        model = get_whisper_model()

        # Transcribe audio.
        segments, info = model.transcribe(
            temp_path,
            beam_size=5,
            vad_filter=True,
        )

        transcript_segments = []
        full_text = []

        for segment in segments:
            segment_text = segment.text.strip()

            if segment_text:
                full_text.append(segment_text)

                transcript_segments.append({
                    "start": round(segment.start, 2),
                    "end": round(segment.end, 2),
                    "text": segment_text,
                })

        transcript = " ".join(full_text)

        return {
            "success": True,
            "service": "VEDA BOOK AI",
            "filename": filename,
            "language": info.language,
            "language_probability": round(
                info.language_probability,
                3,
            ),
            "characters_extracted": len(transcript),
            "text": transcript,
            "segments": transcript_segments,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Transcription failed: {error}",
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()
