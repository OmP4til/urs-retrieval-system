"""
Unlimited-OCR integration for requirement extraction and preprocessing.

Runs Baidu's Unlimited-OCR vision-language model locally - no API, no key, no
data leaving the machine.

  code:    https://github.com/baidu/Unlimited-OCR
  weights: https://huggingface.co/baidu/Unlimited-OCR

Two stages:
  1. Document parsing - the OCR VLM turns page images into structured markdown.
  2. Requirement structuring - the markdown is turned into the same requirement
     dicts the Gemini path produced, so the rest of the pipeline is unchanged.

Stage 2 is deterministic/rule-based: Unlimited-OCR is a document *parsing* model,
it does not do free-form reasoning, so the semantic judgement Gemini used to
provide is reconstructed from document structure and requirement language.
"""

import functools
import os
import re
import sys
import glob
import html as _html
import shutil
import tempfile
import logging
from typing import List, Dict, Any, Optional, Tuple

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                   handlers=[logging.StreamHandler()])
logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "baidu/Unlimited-OCR"
# Commit of DEFAULT_MODEL_NAME that the processor was built and tested against (see config.py).
DEFAULT_MODEL_REVISION = "17613a82366d5139300f00cf8984aef90dbfe57f"

# Prompts from the upstream README.
SINGLE_IMAGE_PROMPT = "<image>document parsing."
MULTI_PAGE_PROMPT = "<image>Multi page parsing."

# Layout markers emitted by the model, stripped during post-processing.
DET_RE = re.compile(r'<\|det\|>([^<\s]+)(?:\s*\[[^\]]*\])?\s*<\|/det\|>(.*)', re.DOTALL)
SPECIAL_TOKEN_RE = re.compile(r'<\|(?:begin|end)_of_[a-z_]+\|>|<\|/?(?:ref|det|grounding)\|>')

IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff')

# Unlimited-OCR emits tables as HTML rather than markdown, so they are converted
# to pipe-delimited rows that RequirementStructurer already understands.
TABLE_BLOCK_RE = re.compile(r'<table[^>]*>(.*?)</table>', re.DOTALL | re.I)
TABLE_ROW_HTML_RE = re.compile(r'<tr[^>]*>(.*?)</tr>', re.DOTALL | re.I)
TABLE_CELL_HTML_RE = re.compile(r'<t[dh][^>]*>(.*?)</t[dh]>', re.DOTALL | re.I)
HTML_TAG_RE = re.compile(r'<[^>]+>')
# Leftovers when generation is cut mid-marker, e.g. a dangling "title [116,".
ORPHAN_DET_RE = re.compile(
    r'^\s*(?:table|title|text|image|figure|caption|header|footer|list|formula|'
    r'reference|equation)\s*\[[\d,\s]*\]?\s*$', re.I | re.M)


def html_tables_to_rows(text: str) -> str:
    """Rewrite HTML <table> blocks as pipe-delimited rows, one row per line."""
    def _convert(match):
        lines = []
        for row in TABLE_ROW_HTML_RE.findall(match.group(1)):
            cells = [HTML_TAG_RE.sub(' ', c) for c in TABLE_CELL_HTML_RE.findall(row)]
            cells = [re.sub(r'\s+', ' ', c).strip() for c in cells]
            cells = [c for c in cells if c]
            if cells:
                lines.append(' | '.join(cells))
        return '\n' + '\n'.join(lines) + '\n' if lines else '\n'

    return TABLE_BLOCK_RE.sub(_convert, text)


def remove_det(raw: str) -> str:
    """
    Strip <|det|>type [bbox]<|/det|> markers, group lines belonging to the
    same block with a newline, and separate different blocks with a blank line.

    Taken from the post-processing snippet in the Unlimited-OCR README.
    """
    blocks: List[List[str]] = []
    cur: Optional[List[str]] = None
    for line in raw.splitlines():
        line = line.rstrip()
        if not line:
            continue
        m = DET_RE.match(line)
        if m:
            category, content = m.group(1).strip(), m.group(2).strip()
            if category == 'image':
                continue
            if cur is not None:
                blocks.append(cur)
            cur = [content] if content else []
            continue
        if cur is None:
            cur = []
        cur.append(line)
    if cur is not None:
        blocks.append(cur)
    return '\n\n'.join('\n'.join(b) for b in blocks).strip()


def pdf_to_images(pdf_path: str, dpi: int = 300, out_dir: Optional[str] = None) -> List[str]:
    """Rasterise every PDF page to PNG. Returns the page image paths in order."""
    import fitz  # PyMuPDF

    doc = fitz.open(pdf_path)
    tmp_dir = out_dir or tempfile.mkdtemp(prefix='pdf_ocr_')
    os.makedirs(tmp_dir, exist_ok=True)
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    paths = []
    try:
        for i, page in enumerate(doc):
            out = os.path.join(tmp_dir, 'page_{:04d}.png'.format(i + 1))
            page.get_pixmap(matrix=mat).save(out)
            paths.append(out)
    finally:
        doc.close()
    return paths


def _powershell_quote(value: str) -> str:
    """``value`` as a PowerShell single-quoted string: a quote inside it is doubled, not an exit."""
    return "'" + value.replace("'", "''") + "'"


def convert_doc_to_docx(src_path: str, out_dir: Optional[str] = None) -> str:
    """
    Convert a legacy Word 97-2003 .doc (OLE2) to .docx.

    python-docx only reads OOXML, so a real .doc yields an empty string and the
    document looks unreadable. Word is driven over COM through PowerShell, which
    avoids a pywin32 dependency. Converting to .docx rather than to PDF keeps the
    exact text layer and preserves tracked comments, so the comment-pairing path
    keeps working.

    Returns the path to the converted .docx.

    Raises:
        RuntimeError: Word is unavailable or the conversion failed.
    """
    import subprocess

    src = os.path.abspath(src_path)
    if not os.path.exists(src):
        raise RuntimeError("File not found: " + src)

    # A folder made here is removed again if the conversion fails; the caller only ever
    # receives (and cleans up) the folder of a successful one.
    made_here = out_dir is None
    target_dir = out_dir or tempfile.mkdtemp(prefix='doc2docx_')
    os.makedirs(target_dir, exist_ok=True)
    dst = os.path.join(target_dir, os.path.splitext(os.path.basename(src))[0] + '.docx')

    # wdFormatDocumentDefault = 16 (.docx). Open read-only so the source is untouched.
    # AutomationSecurity 3 (msoAutomationSecurityForceDisable): a file opened through COM runs
    # its macros by default, and this one came from an upload.
    # RemovePersonalInformation off: a file saved with it on makes Word ask "Be careful! Parts of
    # your document may include personal information" before saving, even with DisplayAlerts=0, and
    # nobody can answer a hidden Word. It would also strip the reviewers' names from the comments.
    script = (
        "$ErrorActionPreference='Stop';"
        "$w=New-Object -ComObject Word.Application;"
        "$w.Visible=$false;$w.DisplayAlerts=0;$w.AutomationSecurity=3;"
        "try{"
        f"$d=$w.Documents.Open({_powershell_quote(src)},$false,$true);"
        "$d.RemovePersonalInformation=$false;"
        f"$d.SaveAs2({_powershell_quote(dst)},16);"
        "$d.Close($false);"
        "Write-Output 'OK'"
        "}catch{Write-Output ('ERR: '+$_.Exception.Message)}"
        "finally{$w.Quit()}"
    )

    logger.info("Converting legacy .doc via Word COM: %s", os.path.basename(src))
    try:
        proc = subprocess.run(['powershell', '-NoProfile', '-Command', script],
                              capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        if made_here:
            shutil.rmtree(target_dir, ignore_errors=True)
        raise RuntimeError("Could not run Word for .doc conversion: {}".format(e))

    output = (proc.stdout or '').strip()
    if 'OK' not in output or not os.path.exists(dst):
        if made_here:
            shutil.rmtree(target_dir, ignore_errors=True)
        raise RuntimeError(
            "Failed to convert '{}' from legacy .doc. Word reported: {}. "
            "Re-save the file as .docx in Word and upload that instead.".format(
                os.path.basename(src), output or (proc.stderr or '').strip()[:200])
        )

    logger.info("Converted to %s", dst)
    return dst


def _stdout_never_raises(function):
    """
    Keep the model's console echo from killing a run.

    The model prints every token it generates. When stdout is a pipe or a file, which is how
    a worker or a service runs, Windows encodes it as cp1252, and the first character that
    code page lacks (a micro sign, a degree sign, an arrow) raises UnicodeEncodeError in the
    middle of a page that was otherwise read correctly. The text the processor returns never
    comes from stdout, so the echo is switched to replace what it cannot encode, for the
    length of the call.
    """
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        stream = sys.stdout
        reconfigure = getattr(stream, "reconfigure", None)
        previous = getattr(stream, "errors", None)
        changed = False
        if reconfigure is not None and previous not in (None, "replace", "backslashreplace"):
            reconfigure(errors="replace")
            changed = True
        try:
            return function(*args, **kwargs)
        finally:
            if changed:
                reconfigure(errors=previous)
    return wrapper


def _install_cpu_cuda_shim() -> None:
    """
    Make the model's hardcoded .cuda() calls no-ops on a CPU-only build.

    modeling_unlimitedocr.py calls .cuda() on its input tensors in 14 places
    rather than using the module's device, so infer/infer_multi raise
    "Torch not compiled with CUDA enabled" on a CPU-only install. Its
    torch.autocast("cuda", ...) blocks disable themselves on such a build, and
    bfloat16 matmul is supported on CPU, so redirecting .cuda() to a no-op is
    enough to run the model on CPU.

    Only applied when CUDA is genuinely unavailable, and only once.
    """
    import torch

    if torch.cuda.is_available() or getattr(torch, '_uocr_cpu_shim', False):
        return

    def _tensor_cuda(self, *args, **kwargs):
        return self

    def _module_cuda(self, *args, **kwargs):
        return self

    torch.Tensor.cuda = _tensor_cuda
    torch.nn.Module.cuda = _module_cuda
    torch._uocr_cpu_shim = True
    logger.warning("CPU-only torch: redirecting the model's hardcoded .cuda() calls to no-ops")


def _select_device_and_dtype() -> Tuple[str, Any]:
    """
    Pick the best device/dtype this machine can actually run.

    bfloat16 needs Ampere (SM 8.0+); Turing and older get float16 on GPU and
    float32 on CPU. Falls back to CPU when CUDA is missing or VRAM is too small
    for the ~3.4 GB of weights plus activations.
    """
    import torch

    if not torch.cuda.is_available():
        logger.warning("CUDA not available - running Unlimited-OCR on CPU (bfloat16). "
                       "This works but is slow; expect many minutes per page.")
        # bfloat16, not float32: the model casts its image tensors to bfloat16
        # unconditionally, so float32 weights would raise a dtype mismatch.
        return 'cpu', torch.bfloat16

    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / 1024 ** 3
    free_bytes, _ = torch.cuda.mem_get_info(0)
    free_gb = free_bytes / 1024 ** 3

    # 3.34 GB of BF16 weights + activations/KV cache at 32k context.
    if free_gb < 6.0:
        logger.warning(
            "GPU '%s' has %.1f GB free of %.1f GB total - not enough for Unlimited-OCR "
            "(needs ~6 GB+). Falling back to CPU (bfloat16).",
            props.name, free_gb, total_gb)
        return 'cpu', torch.bfloat16

    if props.major >= 8:
        return 'cuda', torch.bfloat16

    logger.info("GPU '%s' is pre-Ampere (SM %d.%d) - using float16 instead of bfloat16.",
                props.name, props.major, props.minor)
    return 'cuda', torch.float16


class InsufficientMemoryError(RuntimeError):
    """The OCR weights cannot be loaded with the memory that is free right now."""


def _available_gib() -> float:
    import psutil
    return psutil.virtual_memory().available / 2 ** 30


def require_free_memory(min_free_gib: float, device: str) -> None:
    """
    Refuse to load the CPU weights when too little RAM is free.

    The weights are memory-mapped. When they do not fit, Windows does not raise MemoryError:
    reading a page fails inside torch as an access violation, which ends the whole process
    without a traceback and takes every other job in it down too. Measured on this project's
    machine: a load with 7.3 GiB free works, with 6.0 GiB free it dies. Checking first turns that
    into an error the job can report. Only the CPU path is checked; it is the one measured.
    """
    if device != 'cpu' or not min_free_gib or min_free_gib <= 0:
        return
    free = _available_gib()
    if free < min_free_gib:
        raise InsufficientMemoryError(
            "Not enough free memory to load the OCR model: {:.1f} GB free, about {:.1f} GB needed. "
            "Close other programs or stop another worker, then upload the PDF again."
            .format(free, min_free_gib))


class UnlimitedOCRProcessor:
    """
    Processes documents using Baidu's Unlimited-OCR for requirement extraction.

    Emits the same requirement dicts the Gemini branch produced, so the
    database, embeddings, and matching code work unchanged.
    """

    def __init__(self,
                 model_name: str = DEFAULT_MODEL_NAME,
                 device: Optional[str] = None,
                 dtype: Optional[Any] = None,
                 dpi: int = 300,
                 image_mode: str = 'base',
                 max_length: int = 32768,
                 cache_dir: Optional[str] = None,
                 lazy: bool = True,
                 min_free_gib: float = 0.0,
                 revision: Optional[str] = DEFAULT_MODEL_REVISION):
        """
        Args:
            model_name: HuggingFace model id or a local path to the weights.
            revision: commit of the model repository to load (None or '' = the repository's
                default branch). The model's own Python code is downloaded and run, so this
                decides which code runs. Not used when model_name is a local folder.
            device: 'cuda' / 'cpu'. Auto-detected when None.
            dtype: torch dtype. Auto-detected when None.
            dpi: rasterisation DPI for PDF pages.
            image_mode: 'base' (image_size=1024, no crop) or 'gundam'
                (base_size=1024, image_size=640, crop_mode=True). Multi-page
                parsing upstream only supports 'base'.
            max_length: generation cap, matches the upstream context length.
            cache_dir: HuggingFace cache directory override.
            lazy: when True the weights are only loaded on first use.
            min_free_gib: on CPU, refuse to load with less free RAM than this (0 = no check).
        """
        self.model_name = model_name
        self.dpi = dpi
        self.image_mode = image_mode
        self.max_length = max_length
        self.cache_dir = cache_dir
        self.min_free_gib = min_free_gib
        self.revision = revision or None

        self._device = device
        self._dtype = dtype
        self.model = None
        self.tokenizer = None

        logger.info("Configured Unlimited-OCR processor with model: %s", model_name)
        if not lazy:
            self.load()

    # ------------------------------------------------------------------ #
    # Model loading
    # ------------------------------------------------------------------ #
    def load(self):
        """Load tokenizer + weights. Idempotent."""
        if self.model is not None:
            return

        from transformers import AutoModel, AutoTokenizer

        if self._device is None or self._dtype is None:
            device, dtype = _select_device_and_dtype()
            self._device = self._device or device
            self._dtype = self._dtype or dtype

        require_free_memory(self.min_free_gib, self._device)
        logger.info("Loading %s onto %s (%s)...", self.model_name, self._device, self._dtype)

        kwargs = {"trust_remote_code": True}
        if self.cache_dir:
            kwargs["cache_dir"] = self.cache_dir
        if self.revision and not os.path.isdir(self.model_name):
            kwargs["revision"] = self.revision
            if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
                logger.warning(
                    "OCR model revision '%s' is a branch or tag, not a commit: the code that "
                    "runs can change when the repository does. Use the full 40-character "
                    "commit hash to pin it.", self.revision)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, **kwargs)
        self.model = AutoModel.from_pretrained(
            self.model_name,
            use_safetensors=True,
            torch_dtype=self._dtype,
            **kwargs,
        )
        if self._device == 'cpu':
            _install_cpu_cuda_shim()

        self.model = self.model.eval()
        if self._device == 'cuda':
            self.model = self.model.cuda()

        logger.info("Unlimited-OCR weights loaded")

    @property
    def device(self) -> Optional[str]:
        return self._device

    # ------------------------------------------------------------------ #
    # Stage 1: document parsing
    # ------------------------------------------------------------------ #
    def _read_saved_results(self, output_path: str) -> str:
        """Model writes markdown per page to output_path; concatenate in order."""
        files = sorted(
            glob.glob(os.path.join(output_path, '**', '*.mmd'), recursive=True) +
            glob.glob(os.path.join(output_path, '**', '*.md'), recursive=True) +
            glob.glob(os.path.join(output_path, '**', '*.txt'), recursive=True)
        )
        parts = []
        for path in files:
            try:
                with open(path, 'r', encoding='utf-8', errors='replace') as f:
                    text = f.read().strip()
                if text:
                    parts.append(text)
            except OSError as e:
                logger.warning("Could not read OCR output %s: %s", path, e)
        return '\n\n'.join(parts)

    def _normalise(self, raw: Any, output_path: str) -> str:
        """Turn whatever infer() returned into clean markdown."""
        if isinstance(raw, (list, tuple)):
            raw = '\n\n'.join(str(x) for x in raw if x)
        text = raw.strip() if isinstance(raw, str) else ''

        if not text:
            text = self._read_saved_results(output_path)

        text = SPECIAL_TOKEN_RE.sub('', remove_det(text))
        # Tables arrive as HTML; turn them into pipe rows the structurer reads.
        text = html_tables_to_rows(text)
        # Anything left is stray markup (<img>, <br>, an unclosed <table>).
        text = HTML_TAG_RE.sub(' ', text)
        # The model emits HTML entities inside table cells (&amp;, &lt;, &nbsp;).
        text = _html.unescape(text)
        # &nbsp; unescapes to U+00A0, which reads as a space but breaks matching.
        text = re.sub(r'[\xa0  ​]', ' ', text)
        # Drop bbox residue left when generation stops mid-marker.
        text = ORPHAN_DET_RE.sub('', text)
        text = re.sub(r'[ \t]{2,}', ' ', text)
        return re.sub(r'\n{3,}', '\n\n', text).strip()

    @_stdout_never_raises
    def parse_images(self, image_files: List[str], output_path: Optional[str] = None) -> str:
        """Parse one or more page images into markdown."""
        if not image_files:
            return ""

        self.load()
        tmp_out = output_path or tempfile.mkdtemp(prefix='uocr_out_')
        os.makedirs(tmp_out, exist_ok=True)

        try:
            if len(image_files) == 1 and self.image_mode == 'gundam':
                logger.info("Parsing 1 page (gundam mode)...")
                raw = self.model.infer(
                    self.tokenizer,
                    prompt=SINGLE_IMAGE_PROMPT,
                    image_file=image_files[0],
                    output_path=tmp_out,
                    base_size=1024, image_size=640, crop_mode=True,
                    max_length=self.max_length,
                    no_repeat_ngram_size=35, ngram_window=128,
                    save_results=True,
                )
            elif len(image_files) == 1:
                logger.info("Parsing 1 page (base mode)...")
                raw = self.model.infer(
                    self.tokenizer,
                    prompt=SINGLE_IMAGE_PROMPT,
                    image_file=image_files[0],
                    output_path=tmp_out,
                    base_size=1024, image_size=1024, crop_mode=False,
                    max_length=self.max_length,
                    no_repeat_ngram_size=35, ngram_window=128,
                    save_results=True,
                )
            else:
                # Multi-page parsing upstream only supports base / image_size=1024.
                logger.info("Parsing %d pages in one shot (base mode)...", len(image_files))
                raw = self.model.infer_multi(
                    self.tokenizer,
                    prompt=MULTI_PAGE_PROMPT,
                    image_files=image_files,
                    output_path=tmp_out,
                    image_size=1024,
                    max_length=self.max_length,
                    no_repeat_ngram_size=35, ngram_window=1024,
                    save_results=True,
                )

            text = self._normalise(raw, tmp_out)
            logger.info("Parsed %s characters of markdown", format(len(text), ','))
            return text
        finally:
            if output_path is None:
                shutil.rmtree(tmp_out, ignore_errors=True)

    def parse_pdf(self, pdf_path: str, output_path: Optional[str] = None) -> str:
        """Rasterise a PDF and parse every page with Unlimited-OCR."""
        tmp_img_dir = tempfile.mkdtemp(prefix='uocr_pages_')
        try:
            pages = pdf_to_images(pdf_path, dpi=self.dpi, out_dir=tmp_img_dir)
            logger.info("Rendered %d page(s) from %s at %d DPI",
                        len(pages), os.path.basename(pdf_path), self.dpi)
            return self.parse_images(pages, output_path=output_path)
        finally:
            shutil.rmtree(tmp_img_dir, ignore_errors=True)

    def parse_document(self, file_path: str, output_path: Optional[str] = None) -> str:
        """
        Parse any supported document into markdown.

        PDFs and images go through Unlimited-OCR. DOCX has a native text layer,
        so it is read directly rather than rasterised - OCR would only lose
        fidelity there.
        """
        ext = os.path.splitext(file_path)[1].lower()

        if ext == '.pdf':
            return self.parse_pdf(file_path, output_path=output_path)
        if ext in IMAGE_EXTS:
            return self.parse_images([file_path], output_path=output_path)
        if ext == '.docx':
            logger.info("DOCX has a native text layer - reading it directly instead of running OCR")
            from utils.extractors import extract_text_from_docx
            return extract_text_from_docx(file_path)

        if ext == '.doc':
            # Legacy OLE2 Word: convert to .docx first, then read the text layer.
            from utils.extractors import extract_text_from_docx
            converted = convert_doc_to_docx(file_path)
            return extract_text_from_docx(converted)

        raise ValueError("Unsupported file type for Unlimited-OCR parsing: " + ext)

    # ------------------------------------------------------------------ #
    # Stage 2: requirement structuring (Gemini-compatible output)
    # ------------------------------------------------------------------ #
    def extract_requirements_holistically(self,
                                          full_document_text: str,
                                          document_name: str = "Technical Document") -> List[Dict[str, Any]]:
        """
        Extract requirements from parsed document text.

        Return shape matches what the Gemini branch produced, so downstream
        storage and matching are unchanged.
        """
        if not full_document_text or len(full_document_text.strip()) < 50:
            logger.warning("Document text too short for analysis")
            return []

        logger.info("Structuring requirements from %d characters of parsed text",
                    len(full_document_text))
        requirements = RequirementStructurer().structure(full_document_text, document_name)
        logger.info("Extracted %d requirements from %s", len(requirements), document_name)
        return requirements

    def extract_comments_and_responses(self,
                                       full_document_text: str,
                                       document_name: str = "Document",
                                       file_bytes: Optional[bytes] = None,
                                       comments: Optional[Dict[str, List[Dict[str, Any]]]] = None,
                                       ) -> List[Dict[str, Any]]:
        """
        Extract commented requirements and their comments/responses.

        Comments come straight from the DOCX comment parts - that is exact
        structural data, so no model is involved and nothing is guessed. For a
        PDF the caller passes them in ``comments`` (see ``utils.pdf_text``).
        """
        if comments:
            structured = comments
        elif file_bytes and document_name.lower().endswith(('.docx', '.doc')):
            structured = _load_docx_comments(file_bytes)
        else:
            logger.warning("Comment extraction needs DOCX file bytes; got %s - returning no comments",
                           document_name)
            return []

        if not structured:
            logger.info("No comments found in %s", document_name)
            return []

        results = []
        for i, (commented_text, comments) in enumerate(structured.items()):
            validated = []
            for c in comments:
                text = (c.get('text') or '').strip()
                if text:
                    validated.append({
                        'comment_text': text,
                        'author': (c.get('author') or 'Unknown').strip(),
                        'comment_type': 'docx_structured',
                        **_picture_fields(c),
                    })
            if not validated or not commented_text.strip():
                continue
            results.append({
                'id': 'UOCR_COMMENT_REQ_{}'.format(i + 1),
                'requirement_text': commented_text.strip(),
                'comments': validated,
                'page_reference': 'Unknown',
                'extracted_by': 'unlimited_ocr_docx_comments',
                'document_name': document_name,
            })

        logger.info("Extracted %d commented requirements from %s", len(results), document_name)
        return results

    def extract_requirements_with_comments_holistically(self,
                                                        full_document_text: str,
                                                        document_name: str = "Document",
                                                        file_bytes: Optional[bytes] = None,
                                                        comments: Optional[Dict[str, List[Dict[str, Any]]]] = None,
                                                        read_from: Optional[bytes] = None,
                                                        ) -> Dict[str, Any]:
        """
        Extract requirements and pair them with their comments: a Word file's by where they stand
        in it (``utils.comment_places``), a PDF's, passed in ``comments``, by the words they are on.

        ``read_from`` is the Word file the text was read from, when that is not ``file_bytes``:
        the one with the text of its pictures typed in.

        Returns {'requirements', 'requirement_comment_pairs', 'total_comments', 'unplaced_comments'}.
        """
        requirements = self.extract_requirements_holistically(full_document_text, document_name)

        pairs = [{'requirement': req, 'comments': []} for req in requirements]

        structured = comments or {}
        if not structured and file_bytes and document_name.lower().endswith(('.docx', '.doc')):
            structured = _load_docx_comments(file_bytes)
            logger.info("Found %d commented text segments in DOCX", len(structured))

        total_comments, unplaced = 0, []
        if structured:
            total_comments, unplaced = pair_word_comments(
                pairs, structured, read_from or file_bytes, document_name)
            requirements = [pair['requirement'] for pair in pairs]

        return {
            'requirements': requirements,
            'requirement_comment_pairs': pairs,
            'total_comments': total_comments,
            'unplaced_comments': unplaced,
            'comments': [],
            'comment_mappings': {},
        }

    def extract_requirements_from_file(self,
                                       file_path: str,
                                       document_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """Convenience: parse a document with OCR, then structure its requirements."""
        text = self.parse_document(file_path)
        return self.extract_requirements_holistically(
            text, document_name or os.path.basename(file_path))


# ---------------------------------------------------------------------- #
# DOCX comment handling (structural - no model involved)
# ---------------------------------------------------------------------- #
def _load_docx_comments(file_bytes: bytes) -> Dict[str, List[Dict[str, Any]]]:
    """Read the DOCX comment parts, mapping commented text -> comment records."""
    try:
        from utils.extractors import get_docx_comments_with_text_mapping
        return get_docx_comments_with_text_mapping(file_bytes) or {}
    except Exception as e:
        logger.warning("Could not extract structured comments: %s", e)
        return {}


def _picture_fields(comment: Dict[str, Any]) -> Dict[str, Any]:
    """What a comment says about its pictures (utils/document_pictures.py), if it has any."""
    return {name: comment[name] for name in ('pictures', 'from_picture') if name in comment}


def _normalise_for_containment(text: str) -> str:
    """
    Reduce text to lowercase alphanumerics for anchor matching.

    Whitespace is removed entirely, not just collapsed. Word stores a comment's
    anchor as a sequence of runs, and formatting boundaries split words
    mid-token: real anchors in the GLATT document include "C IP Unit",
    "A TEX certified" and "sh ould". Comparing on letters alone lets those match
    the requirement text they actually came from.
    """
    return re.sub(r'[^a-z0-9]+', '', (text or '').lower())


def pair_word_comments(pairs: List[Dict[str, Any]], structured: Dict[str, List[Dict[str, Any]]],
                       docx_bytes: Optional[bytes], document_name: str
                       ) -> Tuple[int, List[Dict[str, str]]]:
    """
    Attach comments by where they stand in the Word file, or by the words they are on when there is
    no Word file (a PDF) or it cannot be followed. ``pairs`` is changed in place and can grow.

    Returns the number attached and the comments that were not, as ``{on, comment}``.
    """
    from utils.comment_places import pair_comments, read_places
    try:
        places = read_places(docx_bytes) if docx_bytes else None
    except Exception:  # noqa: BLE001 - the comments are then placed by their wording
        logger.warning("Could not follow where the comments stand in %s", document_name, exc_info=True)
        places = None
    if places is None:
        return _pair_comments_to_requirements(pairs, structured), []
    structurer = RequirementStructurer()
    before = len(pairs)
    attached, left = pair_comments(pairs, structured, places, structurer, document_name)
    if len(pairs) != before:
        requirements = [pair['requirement'] for pair in pairs]
        for number, requirement in enumerate(requirements, 1):
            requirement['id'] = 'UOCR_REQ_{:03d}'.format(number)
        structurer._link_dependencies(requirements)
    return attached, left


def _pair_comments_to_requirements(pairs: List[Dict[str, Any]],
                                   structured: Dict[str, List[Dict[str, Any]]]) -> int:
    """
    Attach each DOCX comment to the requirement it is actually anchored to.

    A DOCX comment records the exact run of text it covers. That anchor is
    structural fact - the document itself says which words were commented on -
    so it is the only thing used here. Two cases:

    1. The anchor sits inside a requirement - the normal "comment on one
       requirement" case.
    2. A requirement sits inside the anchor - the anchor covers a table or a
       whole section, so every requirement within it gets the comment.

    Anything else is left unattached. There is deliberately no similarity
    fallback: guessing which requirement a comment belongs to reads a comment
    onto text its author never wrote it against, and a wrong attribution is
    worse than a missing one. Measured on the GLATT coating URS, the fallback
    attached 2 comments and both were wrong - a dew point figure anchored to
    "STS in degC" landed on "STS Operating temperature required" at 0.702.

    An anchor is also skipped when the same anchor text occurs in more than
    one place in the document, since text alone cannot say which occurrence a
    comment belongs to. The same row labels appear in the compressed air table
    and the chilled water table of that URS, which is how one requirement
    collected both tables' comments.

    Containment requires an anchor of at least MIN_ANCHOR_CHARS so that short
    spans ("Yes", "Required") cannot latch onto unrelated requirements.

    Returns the number of comments attached.
    """
    MIN_ANCHOR_CHARS = 15

    norm_reqs = []
    for pair in pairs:
        text = (pair['requirement'].get('text') or '').strip()
        norm_reqs.append((pair, text, _normalise_for_containment(text)))

    attached = 0
    skipped_ambiguous = 0
    skipped_short = 0
    skipped_unplaced = 0

    def attach(pair, comments, anchor, score, how):
        nonlocal attached
        existing = {c.get('comment_text', '') for c in pair['comments']}
        for comment in comments:
            text = (comment.get('text') or '').strip()
            if not text or text in existing:
                continue
            pair['comments'].append({
                'comment_text': text,
                'author': (comment.get('author') or 'Unknown').strip(),
                'comment_type': 'docx_structured',
                'confidence': score,
                'source': 'docx_structured',
                'match_method': how,
                'matched_to': anchor[:100],
                **_picture_fields(comment),
            })
            existing.add(text)
            attached += 1

    for anchor, comments in structured.items():
        anchor = (anchor or '').strip()
        norm_anchor = _normalise_for_containment(anchor)
        if not norm_anchor:
            continue

        # The same anchor text in two places cannot be told apart by text, so
        # neither occurrence is attached rather than both being attached to
        # both.
        positions = {c.get('anchor_pos') for c in comments if c.get('anchor_pos') is not None}
        if len(positions) > 1:
            skipped_ambiguous += len(comments)
            logger.info("Ambiguous anchor %r occurs %d times; %d comment(s) left unattached",
                        anchor[:60], len(positions), len(comments))
            continue

        if len(norm_anchor) < MIN_ANCHOR_CHARS:
            skipped_short += len(comments)
            logger.info("Anchor %r too short to place; %d comment(s) left unattached",
                        anchor[:60], len(comments))
            continue

        matched_any = False
        for pair, req_text, norm_req in norm_reqs:
            if not norm_req:
                continue
            if norm_anchor in norm_req:
                attach(pair, comments, anchor, 1.0, 'anchor_in_requirement')
                matched_any = True
            elif norm_req in norm_anchor:
                # Anchor spans a table or section containing this requirement;
                # every requirement inside it is commented.
                attach(pair, comments, anchor, 1.0, 'requirement_in_anchor')
                matched_any = True

        if not matched_any:
            skipped_unplaced += len(comments)
            logger.info("No requirement contains or is contained by anchor %r; "
                        "%d comment(s) left unattached", anchor[:60], len(comments))

    if skipped_ambiguous or skipped_short or skipped_unplaced:
        logger.info("Comments left unattached - %d ambiguous anchor, %d anchor too short, "
                    "%d no containing requirement", skipped_ambiguous, skipped_short,
                    skipped_unplaced)

    return attached


# ---------------------------------------------------------------------- #
# Rule-based requirement structuring
# ---------------------------------------------------------------------- #
class RequirementStructurer:
    """
    Turns parsed document markdown into requirement records.

    Replaces the semantic judgement Gemini used to supply with explicit,
    inspectable rules over document structure and requirement language.
    """

    # Modal verbs, strongest first. Drives both detection and priority.
    MODALS = [
        (re.compile(r'\bshall\b', re.I), 'critical', 0.95),
        (re.compile(r'\bmust\b', re.I), 'critical', 0.95),
        (re.compile(r'\b(?:is|are) required to\b', re.I), 'critical', 0.93),
        (re.compile(r'\brequired\b|\bmandatory\b', re.I), 'high', 0.88),
        (re.compile(r'\bshould\b', re.I), 'high', 0.82),
        (re.compile(r'\b(?:to be|will be) provided\b', re.I), 'high', 0.85),
        (re.compile(r'\bwill\b', re.I), 'medium', 0.75),
        (re.compile(r'\bmay\b|\bcan be\b|\boptional\b|\bpreferred\b|\bdesirable\b', re.I), 'low', 0.65),
    ]

    # Non-modal signals: spec sheets and tables rarely use "shall".
    SPEC_PATTERNS = [
        re.compile(r'\b(?:min|max|minimum|maximum|not less than|not more than|at least|up to)\b', re.I),
        re.compile(r'\b(?:capacity|accuracy|tolerance|range|rating|speed|pressure|temperature|'
                   r'flow|volume|voltage|power|dimension|weight|material)\b\s*[:\-]', re.I),
        re.compile(r'[\d.]+\s*(?:mm|cm|kg|g|ml|bar|psi|kw|kva|hz|rpm|ppm|lpm|cfm|'
                   r'°c|deg\s*c|%|µm|um|nm|mbar)\b', re.I),
        re.compile(r'\bcompl(?:y|iant|iance)\b|\bin accordance with\b|\bas per\b|\bconform', re.I),
        re.compile(r'\bmaterials? of construction\b|\bMOC\b', re.I),
    ]

    CATEGORIES = [
        ('safety', ['safety', 'hazard', 'interlock', 'emergency stop', 'e-stop', 'guard', 'protective',
                    'explosion', 'atex', 'risk', 'lockout', 'alarm', 'fail-safe', 'failsafe']),
        ('compliance', ['gmp', 'cgmp', 'cfr', 'part 11', 'gamp', 'iso ', 'iec ', 'astm',
                        'asme', 'usp', 'fda', 'regulatory', 'audit trail', 'validation', 'qualification',
                        'compliance', 'directive', 'standard']),
        ('performance', ['capacity', 'throughput', 'efficiency', 'output', 'yield', 'accuracy', 'precision',
                         'speed', 'cycle time', 'uptime', 'availability', 'tolerance', 'repeatability']),
        ('material', ['material', 'stainless', 'ss316', 'ss 316', 'aisi', 'contact part', 'gasket', 'seal',
                      'elastomer', 'ptfe', 'silicone', 'surface finish', 'corrosion']),
        ('electrical', ['electrical', 'voltage', 'power supply', 'phase', 'earthing', 'grounding', 'motor',
                        'vfd', 'panel', 'wiring', 'cable', 'ip55', 'ip65', 'kw', 'kva']),
        ('control', ['plc', 'hmi', 'scada', 'software', 'recipe', 'automation', 'control system', 'sensor',
                     'interface', 'set point', 'setpoint', 'report', 'audit', 'user access',
                     'password', 'login', 'batch record']),
        ('environmental', ['environment', 'humidity', 'ambient', 'noise', 'dust',
                           'emission', 'effluent', 'ventilation', 'hvac', 'clean room', 'cleanroom']),
        ('maintenance', ['maintenance', 'spare', 'service', 'lubricat', 'calibrat', 'cleaning', 'cip',
                         'sip', 'washdown', 'accessib', 'replace', 'wear part']),
        ('documentation', ['document', 'manual', 'drawing', 'certificate', 'datasheet', 'sop',
                           'p&id', 'traceability', 'as-built']),
        ('operational', ['operator', 'operation', 'start-up', 'startup', 'shutdown', 'changeover',
                         'loading', 'unloading', 'handling', 'procedure', 'training']),
        ('design', ['design', 'construction', 'dimension', 'layout', 'footprint', 'mounting', 'assembly',
                    'configuration', 'geometry', 'structure']),
    ]

    STANDARD_RE = re.compile(
        r'\b(?:ISO|IEC|EN|DIN|ASTM|ASME|ANSI|BS|NFPA|UL|USP|IEEE|API)\s?[-–]?\s?\d[\w.\-]*'
        r'|\b21\s?CFR\s?(?:Part\s?)?\d+'
        r'|\bGAMP\s?5?\b|\bcGMP\b|\bGMP\b|\bATEX\b|\bCE\s?mark(?:ing|ed)?\b|\bEU\s?GMP\b',
        re.I)

    PARAM_RE = re.compile(
        r'(?P<value>[<>≤≥]?\s?\d+(?:[.,]\d+)?(?:\s?[-–±]\s?\d+(?:[.,]\d+)?)?)\s*'
        r'(?P<unit>mm|cm|kg|mg|ml|mbar|bar|psi|kW|kVA|Hz|rpm|°C|degC|%|ppm|µm|um|nm|'
        r'lpm|cfm|m3/h|m³/h|min|sec|hrs?|inch|[LVAWgs])\b')

    HEADING_RE = re.compile(r'^\s*(?:#{1,6}\s+(?P<h>.+)|(?P<num>\d+(?:\.\d+)*)[.)]?\s+(?P<t>[A-Z][^.]{2,80}))\s*$')
    BULLET_RE = re.compile(r'^\s*(?:[-*+•·]|\(?[a-z0-9]{1,3}[.)])\s+')
    # Row-number cell, e.g. "14" or "3."
    INDEX_CELL_RE = re.compile(r'^\d{1,3}[.)]?$')
    # A row that opens with its own requirement number, e.g. "URS-DE-1.13 | ..." or "UR_FR-79 | ...",
    # perhaps after a row number. The customer numbered it, so it is a requirement whatever its words.
    NUMBERED_ROW_RE = re.compile(
        r'^\|?\s*(?:\d{1,3}[.)]?\s*\|\s*)?[A-Z]{2,6}[-_][A-Z]{1,5}[-_ ]?\d+(?:\.\d+)*\s*\|')
    # Status/tick columns that carry no requirement text of their own.
    STATUS_CELL_RE = re.compile(
        r'^(?:yes|no|y|n|required|not\s+required|mandatory|optional|applicable|'
        r'not\s+applicable|n\.?\s*/?\s*a\.?|na|nil|none|tbd|ok|✓|✔|×|x)$', re.I)
    NOISE_RE = re.compile(r'^\s*(?:page\s+\d+|\d+\s*/\s*\d+|rev\.?\s*\d+|confidential|table of contents)\s*$', re.I)

    MIN_LEN = 25
    MAX_LEN = 1200
    # A table cell is already a discrete item, so short entries such as
    # "GA Drawing" or "Spare Part List" are real deliverables, not fragments.
    TABLE_MIN_LEN = 8

    def structure(self, text: str, document_name: str) -> List[Dict[str, Any]]:
        candidates = self._collect_candidates(text)

        requirements: List[Dict[str, Any]] = []
        seen = set()

        for statement, scoring_text, section in candidates:
            priority, confidence = self._score(scoring_text)
            if priority is None and self.NUMBERED_ROW_RE.match(scoring_text):
                priority, confidence = 'medium', 0.7
            if priority is None:
                continue

            # The whole text: two rows that open the same way can end differently.
            key = re.sub(r'\W+', '', statement.lower())
            if key in seen:
                continue
            seen.add(key)

            requirements.append(self._describe(
                statement, section, section or document_name, priority, confidence,
                len(requirements) + 1))

        self._link_dependencies(requirements)
        return requirements

    def requirement(self, statement: str, context: str, number: int) -> Dict[str, Any]:
        """A statement already known to be a requirement, described the way ``structure`` does."""
        priority, confidence = self._score(statement)
        return self._describe(statement, context, context, priority or 'medium',
                              confidence or 0.7, number)

    def line(self, raw: str) -> str:
        """One line of a document, a table row with " | " between its cells, worded as it is stored."""
        readable = self._clean_table_row(raw) if '|' in raw else self.BULLET_RE.sub('', raw.strip())
        return self._clean(readable, min_len=self.TABLE_MIN_LEN)

    def _describe(self, statement: str, section: str, context: str, priority: str,
                  confidence: float, number: int) -> Dict[str, Any]:
        category, subcategory = self._categorise(statement, section)
        return {
            'id': 'UOCR_REQ_{:03d}'.format(number),
            'text': statement,
            'category': category,
            'subcategory': subcategory,
            'confidence': confidence,
            'source_context': context,
            'priority': priority,
            'technical_parameters': self._parameters(statement),
            'dependencies': [],
            'compliance_standards': self._standards(statement),
            'notes': '',
            'extraction_method': 'unlimited_ocr_holistic',
        }

    # -- candidate collection ------------------------------------------ #
    def _collect_candidates(self, text: str) -> List[Tuple[str, str]]:
        """Walk the markdown, tracking the current section heading."""
        candidates: List[Tuple[str, str]] = []
        state = {'section': ''}
        buffer: List[str] = []

        def flush():
            if not buffer:
                return
            para = ' '.join(buffer).strip()
            del buffer[:]
            for sentence in self._split_sentences(para):
                candidates.append((sentence, sentence, state['section'], False))

        for line in text.splitlines():
            stripped = line.strip()

            if not stripped or self.NOISE_RE.match(stripped):
                flush()
                continue

            heading = self.HEADING_RE.match(stripped)
            if heading:
                flush()
                if heading.group('h'):
                    state['section'] = heading.group('h').strip()
                else:
                    state['section'] = (heading.group('num') + ' ' + heading.group('t')).strip()
                continue

            # Any pipe-delimited line: markdown rows from OCR, and DOCX table
            # rows, which extract_text_from_docx joins with " | " and which
            # carry no outer pipes.
            if '|' in stripped:
                flush()
                if self._is_header_row(stripped) or self._is_identity_field(stripped):
                    continue
                # Score against the whole original row so status cells such as
                # "Required" still register, but store only the readable part.
                readable = self._clean_table_row(stripped)
                if len(readable) > self.MAX_LEN:
                    # Too long to be one requirement, and a row that is too long would be
                    # dropped whole: take its sentences one by one. Each is still judged by
                    # the whole row, which is what says it is a requirement.
                    for part in self._split_long_row(readable):
                        candidates.append((part, stripped, state['section'], True))
                elif readable:
                    candidates.append((readable, stripped, state['section'], True))
                continue

            if self.BULLET_RE.match(stripped):
                flush()
                bullet = self.BULLET_RE.sub('', stripped).strip()
                candidates.append((bullet, bullet, state['section'], False))
                continue

            buffer.append(stripped)

        flush()

        cleaned = []
        for raw, scoring_text, section, is_table in candidates:
            min_len = self.TABLE_MIN_LEN if is_table else self.MIN_LEN
            statement = self._clean(raw, min_len=min_len)
            if statement:
                cleaned.append((statement, scoring_text, section))
        return cleaned

    # Words that head a table column. A row made only of these names the columns and asks for nothing.
    HEADER_CELLS = frozenset((
        'sr no', 's no', 'sl no', 'sr', 'no', 'number', 'item', 'description', 'particulars',
        'requirement', 'requirements', 'requirement description', 'details', 'document details',
        'required', 'mandatory', 'desirable', 'mandatory desirable', 'vendor comment',
        'vendor comments', 'vendor response', 'comment', 'comments', 'remarks', 'compliance',
        'abbreviation', 'full form', 'function', 'department', 'name', 'name and designation',
        'sign and date', 'signature', 'date', 'current document', 'previous document',
        'revision history', 'parameter', 'specification', 'unit', 'value',
    ))

    # Form fields that say which machine or document this is. They are answers, not requirements.
    IDENTITY_LABELS = frozenset((
        'name of equipment system', 'name of equipment', 'name of system', 'equipment name', 'name',
        'preferred make', 'preferred model', 'preferred model no', 'model no', 'model number',
        'supplier s name', 'supplier name', 'required number', 'urs number', 'urs no',
        'department', 'area', 'location',
    ))

    @staticmethod
    def _plain_cell(cell: str) -> str:
        """Lower case, letters and digits only: "Sr. No." and "( / )" become "sr no" and ""."""
        return ' '.join(re.findall(r'[a-z0-9]+', cell.lower()))

    def _is_header_row(self, line: str) -> bool:
        words = [w for w in (self._plain_cell(c) for c in line.split('|')) if w]
        return len(words) >= 2 and all(w in self.HEADER_CELLS for w in words)

    def _is_identity_field(self, line: str) -> bool:
        """
        A "label | : | value" row naming the equipment, e.g. "Preferred make | : | ACG". The
        lone ":" column is what marks a form field, so a requirement table that happens to have a
        "Make" column is not affected.
        """
        cells = [c.strip() for c in line.split('|')]
        return (len(cells) >= 2 and cells[1] == ':'
                and self._plain_cell(cells[0]) in self.IDENTITY_LABELS)

    # A row's leading cells ("UR_SM-06 - Data storage") are repeated in front of each of its
    # sentences when it is split, so a sentence still says what it is about.
    MAX_ROW_LABEL = 200

    def _split_long_row(self, readable: str) -> List[str]:
        cells = readable.split(' - ')
        longest = max(range(len(cells)), key=lambda i: len(cells[i]))
        label = ' - '.join(cells[:longest])
        if not label or len(label) > self.MAX_ROW_LABEL:
            label, body = '', readable
        else:
            body = ' - '.join(cells[longest:])
        room = self.MAX_LEN - (len(label) + 3 if label else 0)

        parts = []
        for sentence in self._split_sentences(body):
            # A "sentence" with no punctuation to split at is cut between words, not lost.
            while len(sentence) > room:
                cut = sentence.rfind(' ', 0, room)
                cut = cut if cut > 0 else room
                parts.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                parts.append(sentence)
        return ['{} - {}'.format(label, part) if label else part for part in parts]

    def _clean_table_row(self, line: str) -> str:
        """
        Turn a pipe-delimited table row into readable requirement text.

        Drops the leading row number and status/tick columns ("Yes", "Required",
        "N/A"), which are table scaffolding rather than requirement content, and
        joins what is left with " - ".
        """
        # Word emits non-breaking and narrow spaces inside table cells, which
        # otherwise stop status cells like "Required" from being recognised.
        line = re.sub(r'[\xa0  ​]', ' ', line)
        cells = [re.sub(r'\s+', ' ', c).strip() for c in line.split('|')]
        kept = []
        for i, cell in enumerate(cells):
            if not cell or set(cell) <= set('-–—: '):
                continue
            if i == 0 and self.INDEX_CELL_RE.match(cell):
                continue
            # Status cells are often punctuated ("Required.", "Yes,").
            if self.STATUS_CELL_RE.match(cell.strip(' .,;:')):
                continue
            if kept and kept[-1].lower() == cell.lower():
                continue
            kept.append(cell)
        return ' - '.join(kept)

    @staticmethod
    def _split_sentences(paragraph: str) -> List[str]:
        parts = re.split(r'(?<=[.;:])\s+(?=[A-Z(\d])', paragraph)
        return [p.strip() for p in parts if p.strip()]

    def _clean(self, s: str, min_len: int = None) -> str:
        s = re.sub(r'[\xa0  ​]', ' ', s)
        s = re.sub(r'\*\*|__|`', '', s).strip()
        # "P& ID" -> "P&ID". Requires a word char immediately before the
        # ampersand, so "Research & Development" is left alone.
        s = re.sub(r'(?<=\w)&\s+(?=\w)', '&', s)
        # Leader dots and rules left over from contents pages and form lines.
        s = re.sub(r'[.]{3,}|[_]{3,}|[-–—]{3,}', ' ', s)
        # Balance spacing around a slash only when it is already spaced on one
        # side, so "Parts /TSE" is fixed while units like "kg/L" are untouched.
        s = re.sub(r'(?<=\S) /(?=\S)', ' / ', s)
        s = re.sub(r'(?<=\S)/ (?=\S)', ' / ', s)
        s = re.sub(r'\s+([,;:.])', r'\1', s)
        s = re.sub(r'\s{2,}', ' ', s).strip()
        s = s.strip(' .;:-')
        if len(s) < (self.MIN_LEN if min_len is None else min_len) or len(s) > self.MAX_LEN:
            return ''
        if not re.search(r'[A-Za-z]{3}', s):
            return ''
        return s

    # -- scoring -------------------------------------------------------- #
    def _score(self, statement: str) -> Tuple[Optional[str], float]:
        for pattern, priority, confidence in self.MODALS:
            if pattern.search(statement):
                if priority == 'high' and re.search(r'\bcritical\b|\bsafety\b|\bgmp\b|\bmandator',
                                                    statement, re.I):
                    priority = 'critical'
                    confidence = min(0.97, confidence + 0.05)
                return priority, round(confidence, 2)

        hits = sum(1 for p in self.SPEC_PATTERNS if p.search(statement))
        if hits >= 2:
            return 'medium', 0.75
        if hits == 1 and len(statement) >= 40:
            return 'medium', 0.65
        return None, 0.0

    def _categorise(self, statement: str, section: str) -> Tuple[str, str]:
        haystack = (section + ' ' + statement).lower()
        scores: Dict[str, int] = {}
        for name, keywords in self.CATEGORIES:
            hit = sum(1 for kw in keywords if kw in haystack)
            if hit:
                scores[name] = hit
        if not scores:
            return 'functional', ''

        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        category = ordered[0][0]
        subcategory = ordered[1][0] if len(ordered) > 1 else (section[:60] if section else '')
        return category, subcategory

    def _parameters(self, statement: str) -> Dict[str, str]:
        params: Dict[str, str] = {}
        for i, m in enumerate(self.PARAM_RE.finditer(statement), start=1):
            value = re.sub(r'\s+', '', m.group('value'))
            params['param_{}'.format(i)] = value + ' ' + m.group('unit')
        return params

    def _standards(self, statement: str) -> List[str]:
        found = [re.sub(r'\s+', ' ', m.group(0)).strip() for m in self.STANDARD_RE.finditer(statement)]
        return sorted(set(found))

    def _link_dependencies(self, requirements: List[Dict[str, Any]]) -> None:
        """Link requirements that share a section heading."""
        by_section: Dict[str, List[str]] = {}
        for req in requirements:
            by_section.setdefault(req['source_context'], []).append(req['id'])

        for req in requirements:
            siblings = [rid for rid in by_section.get(req['source_context'], []) if rid != req['id']]
            req['dependencies'] = siblings[:5]


def build_processor_from_env() -> UnlimitedOCRProcessor:
    """Construct a processor using the values in config.py / the environment."""
    try:
        from config import (UNLIMITED_OCR_MODEL, UNLIMITED_OCR_DPI,
                            UNLIMITED_OCR_IMAGE_MODE, UNLIMITED_OCR_MAX_LENGTH,
                            UNLIMITED_OCR_DEVICE, UNLIMITED_OCR_CACHE_DIR,
                            UNLIMITED_OCR_MIN_FREE_GB, UNLIMITED_OCR_REVISION)
    except ImportError:
        UNLIMITED_OCR_MODEL = os.getenv('UNLIMITED_OCR_MODEL', DEFAULT_MODEL_NAME)
        UNLIMITED_OCR_DPI = int(os.getenv('UNLIMITED_OCR_DPI', '300'))
        UNLIMITED_OCR_IMAGE_MODE = os.getenv('UNLIMITED_OCR_IMAGE_MODE', 'base')
        UNLIMITED_OCR_MAX_LENGTH = int(os.getenv('UNLIMITED_OCR_MAX_LENGTH', '32768'))
        UNLIMITED_OCR_DEVICE = os.getenv('UNLIMITED_OCR_DEVICE') or None
        UNLIMITED_OCR_CACHE_DIR = os.getenv('UNLIMITED_OCR_CACHE_DIR') or None
        UNLIMITED_OCR_MIN_FREE_GB = float(os.getenv('UNLIMITED_OCR_MIN_FREE_GB', '7'))
        UNLIMITED_OCR_REVISION = os.getenv('UNLIMITED_OCR_REVISION', DEFAULT_MODEL_REVISION)

    return UnlimitedOCRProcessor(
        model_name=UNLIMITED_OCR_MODEL,
        device=UNLIMITED_OCR_DEVICE,
        dpi=UNLIMITED_OCR_DPI,
        image_mode=UNLIMITED_OCR_IMAGE_MODE,
        max_length=UNLIMITED_OCR_MAX_LENGTH,
        cache_dir=UNLIMITED_OCR_CACHE_DIR,
        min_free_gib=UNLIMITED_OCR_MIN_FREE_GB,
        revision=UNLIMITED_OCR_REVISION,
    )
