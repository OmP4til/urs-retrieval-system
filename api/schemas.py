"""Response models. They document the API and keep its shapes stable."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from utils.document_profiles import MAX_CUSTOMER_CHARS
from utils.responses import MAX_AUTHOR_CHARS, MAX_TEXT_CHARS


class Health(BaseModel):
    status: str                 # "ok" or "degraded"
    requirements_db: bool
    jobs_db: bool


class Document(BaseModel):
    id: int
    name: str
    requirement_count: int
    customer: Optional[str] = None
    machine_types: List[str] = Field(default_factory=list)


class ProfileOptions(BaseModel):
    """What the customer and machine type fields offer."""
    customers: List[str]
    machine_types: List[str]


class ProfileBody(BaseModel):
    customer: Optional[str] = Field(default=None, max_length=MAX_CUSTOMER_CHARS)
    machine_types: List[str] = Field(default_factory=list, max_length=50)


class DocumentProfile(BaseModel):
    customer: Optional[str] = None
    machine_types: List[str]


class Comment(BaseModel):
    text: str
    author: str
    type: Optional[str] = None


class Requirement(BaseModel):
    id: int
    text: str
    category: str
    priority: str
    comments: List[Comment]


class Job(BaseModel):
    id: int
    queue: str
    task: str
    document_id: Optional[int] = None     # match jobs
    document_name: Optional[str] = None   # upload jobs
    mode: Optional[str] = None            # upload jobs: match | store | comments
    status: str                 # queued | running | succeeded | failed | cancelled
    stage: Optional[str] = None  # parsing | structuring | comments | storing | master | historical | failed
    done: int = 0
    total: int = 0
    error: Optional[str] = None


class JobListItem(Job):
    created_at: Optional[str] = None      # ISO timestamp: when the job was queued


class JobCreated(BaseModel):
    job_id: int


class UploadAccepted(BaseModel):
    """
    The outcome of an upload.

    ``document_id`` is null for a new file: a document's id comes from its stored
    rows, so it exists only once the job has saved them (read it from the job's
    result). ``job_id`` is null when there was nothing to do - the document was
    already stored and the mode was ``store``.
    """
    document_id: Optional[int] = None
    job_id: Optional[int] = None
    existing: bool = False
    message: Optional[str] = None


# A finished job's result. Its shape depends on the job:
#   match_document   {document, counts, deviation, historical, no_match}
#   process_document {mode, document, extracted, added, skipped, ..., match_job_id}
#                    or, in comments mode, {mode, document, commented_requirements, ...}
JobResult = Dict[str, Any]


class ResponseBody(BaseModel):
    """What a reviewer sends to save a response."""
    text: str = Field(max_length=MAX_TEXT_CHARS)
    # The version of the response the reviewer was looking at; 0 if there was none yet.
    based_on_version: int = Field(ge=0, le=2**31 - 1)
    # A self-declared display name. There is no login, so this is a label, not proof.
    author: Optional[str] = Field(default=None, max_length=MAX_AUTHOR_CHARS)

    @field_validator("author")
    @classmethod
    def tidy_author(cls, value: Optional[str]) -> Optional[str]:
        return _tidy_author(value)


def _tidy_author(value: Optional[str]) -> Optional[str]:
    """A display name with control characters turned into spaces and whitespace collapsed."""
    if value is None:
        return None
    # Control characters become spaces (a tab between two words must not glue them
    # together), then runs of whitespace collapse to one.
    spaced = "".join(" " if ch < " " or ch == "\x7f" else ch for ch in value)
    cleaned = " ".join(spaced.split())
    return cleaned or None


class FeedbackItem(BaseModel):
    """One verdict: this requirement's match is right, wrong, or the verdict is withdrawn."""
    requirement_id: int
    verdict: Literal["correct", "incorrect", "cleared"]
    # What the reviewer was looking at, kept so a confirmed match can be shown again.
    layer: Literal["master", "historical"]
    matched_requirement: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    match_source: Optional[str] = Field(default=None, max_length=1000)
    deviation_id: Optional[str] = Field(default=None, max_length=200)
    comments: Optional[str] = Field(default=None, max_length=MAX_TEXT_CHARS)
    similarity: Optional[float] = Field(default=None, ge=0, le=1)


class FeedbackBody(BaseModel):
    items: List[FeedbackItem] = Field(min_length=1, max_length=500)
    # A self-declared display name. There is no login, so this is a label, not proof.
    author: Optional[str] = Field(default=None, max_length=MAX_AUTHOR_CHARS)

    @field_validator("author")
    @classmethod
    def tidy_author(cls, value: Optional[str]) -> Optional[str]:
        return _tidy_author(value)


class FeedbackVerdict(BaseModel):
    """A reviewer's current verdict on one requirement's match."""
    requirement_id: int
    matched_requirement: str
    verdict: str
    layer: str
    author: Optional[str] = None
    created_at: Optional[str] = None


class FeedbackSummary(BaseModel):
    """What reviewers have taught the system so far."""
    total: int
    correct: int
    incorrect: int
    base_threshold: float
    # The historical accept threshold matching uses now (learned when there is enough evidence).
    threshold_in_use: float
    learned_threshold: Optional[Dict[str, Any]] = None


class ReviewerResponse(BaseModel):
    requirement_id: int
    document_id: int
    text: str
    author: Optional[str] = None
    version: int
    updated_at: Optional[str] = None


class ResponseVersion(BaseModel):
    """One saved version of a response. The history keeps every one."""
    requirement_id: int
    version: int
    text: str
    author: Optional[str] = None
    saved_at: str


class MasterDatabaseStats(BaseModel):
    """Row counts of the master workbook. ``available`` is false if it cannot be read."""
    available: bool
    total_requirements: int
    requirements_with_responses: int
    requirements_without_responses: int
    unique_deviation_ids: int

class UnplacedResponse(BaseModel):
    requirement_id: int
    text: str
    reason: str


class WordExport(BaseModel):
    """What downloading the Word file with the responses in it would do."""
    available: bool
    message: Optional[str] = None
    responses: int = 0
    in_column: int = 0
    columns: List[str] = []
    as_comments: int = 0
    already_there: int = 0
    unplaced: List[UnplacedResponse] = []

