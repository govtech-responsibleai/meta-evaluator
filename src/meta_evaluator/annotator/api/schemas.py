"""Pydantic request/response models for annotation API."""

from pydantic import BaseModel, Field, field_validator

from meta_evaluator.eval_task import MultiLabelSchema

MAX_ANNOTATOR_NAME_LENGTH = 100


class CreateSessionRequest(BaseModel):
    """Request to create a new annotation session."""

    annotator_name: str = Field(..., min_length=1, max_length=MAX_ANNOTATOR_NAME_LENGTH)

    @field_validator("annotator_name")
    @classmethod
    def validate_annotator_name(cls, value: str) -> str:
        """Reject empty names and names with path separators or NUL bytes.

        Args:
            value: Requested annotator name.

        Returns:
            str: Validated annotator name.

        Raises:
            ValueError: If value is blank or contains forward slashes, backslashes, or NUL bytes.
        """
        if not value or not value.strip():
            raise ValueError("Annotator name cannot be empty")
        if "/" in value or "\\" in value or "\x00" in value:
            raise ValueError(
                "Annotator name cannot contain path separators or NUL bytes"
            )
        return value


class CreateSessionResponse(BaseModel):
    """Response after creating a session."""

    run_id: str
    annotator_id: str
    total_samples: int
    resumed: bool = False
    annotated_count: int = 0


class TaskConfigResponse(BaseModel):
    """Response containing task configuration.

    A multi-label task serializes its schema as a ``MultiLabelSchema``, i.e. a
    ``{"outcomes": [...]}`` object, so the frontend can distinguish it from a
    bare single-select list and from ``null`` (free-form).
    """

    task_schemas: dict[str, list[str] | MultiLabelSchema | None]
    prompt_columns: list[str] | None
    response_columns: list[str]
    annotation_prompt: str
    required_tasks: list[str]


class SampleResponse(BaseModel):
    """Response containing a single sample's data."""

    index: int
    total: int
    sample_id: str
    prompt_data: dict[str, str] | None
    response_data: dict[str, str]
    previous_annotation: dict[str, str | list[str]] | None = None


class SubmitAnnotationRequest(BaseModel):
    """Request to submit an annotation.

    A multi-label outcome is the full ordered vector (each slot holds the
    outcome name if selected or ``"FALSE"`` if not); single-select and free-form
    outcomes remain plain strings.
    """

    run_id: str
    sample_index: int = Field(..., ge=0)
    outcomes: dict[str, str | list[str]]


class SubmitAnnotationResponse(BaseModel):
    """Response after submitting annotation."""

    success: bool
    annotated_count: int
    auto_saved: bool


class ProgressResponse(BaseModel):
    """Response containing annotation progress."""

    run_id: str
    annotated_count: int
    total_samples: int
    incomplete_indices: list[int]


class ExportRequest(BaseModel):
    """Request to export annotations."""

    run_id: str


class ExportResponse(BaseModel):
    """Response after export."""

    metadata_file: str
    data_file: str
    total_count: int
    succeeded_count: int
    error_count: int
