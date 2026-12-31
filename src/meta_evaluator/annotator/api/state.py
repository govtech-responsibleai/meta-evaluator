"""In-memory session state manager for annotation API."""

import itertools
import logging
import os
import re
import threading
import uuid
from datetime import datetime

import polars as pl

from meta_evaluator.annotator.api.schemas import (
    CreateSessionResponse,
    ExportResponse,
    ProgressResponse,
    SampleResponse,
    SubmitAnnotationResponse,
    is_annotator_name_too_long,
)
from meta_evaluator.annotator.exceptions import (
    AnnotationValidationError,
    AnnotatorNameTooLongError,
    SaveError,
    SessionLimitError,
)
from meta_evaluator.data import EvalData
from meta_evaluator.eval_task import EvalTask, MultiLabelSchema
from meta_evaluator.results import HumanAnnotationResultsBuilder

_RUN_ID_PATTERN = r"annotation_run_[0-9]{8}_[0-9]{6}_[0-9a-f]{8}"

# Maximum number of sessions that a SessionStore keeps in memory.
MAX_SESSIONS = 1000


def _generate_run_id() -> str:
    """Generate a unique run ID.

    Returns:
        str: Run ID in format 'annotation_run_YYYYMMDD_HHMMSS_XXXXXXXX'.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = str(uuid.uuid4())[:8]
    return f"annotation_run_{timestamp}_{unique_id}"


def _validate_annotator_name(annotator_name: str) -> None:
    """Validate that an annotator name is non-empty and safe in filenames.

    Args:
        annotator_name: Raw annotator name.

    Raises:
        ValueError: If annotator_name is blank or contains path separators or NUL bytes.
        AnnotatorNameTooLongError: If annotator_name is larger than
            MAX_ANNOTATOR_NAME_BYTES in UTF-8.
    """
    if not annotator_name or not annotator_name.strip():
        raise ValueError("Annotator name cannot be empty")
    if is_annotator_name_too_long(annotator_name):
        raise AnnotatorNameTooLongError()
    if "/" in annotator_name or "\\" in annotator_name or "\x00" in annotator_name:
        raise ValueError("Annotator name cannot contain path separators or NUL bytes")


def _generate_annotator_id(annotator_name: str) -> str:
    """Generate sanitized annotator ID from name.

    Args:
        annotator_name: Raw annotator name.

    Returns:
        str: Sanitized annotator ID.

    Raises:
        ValueError: If annotator_name is empty.
    """
    if not annotator_name or not annotator_name.strip():
        raise ValueError("Annotator name cannot be empty")
    annotator_id = annotator_name.lower().strip()
    annotator_id = re.sub(r"[^a-z0-9_-]", "_", annotator_id)
    annotator_id = re.sub(r"_+", "_", annotator_id)
    annotator_id = annotator_id.strip("_")
    if not annotator_id or not annotator_id[0].isalpha():
        annotator_id = f"user_{annotator_id}"
    return annotator_id


class _Session:
    """Internal session state."""

    def __init__(
        self,
        run_id: str,
        annotator_id: str,
        annotator_name: str,
        builder: HumanAnnotationResultsBuilder,
        sample_ids: tuple[str, ...],
        created_order: int,
    ):
        """Initialize session.

        Args:
            run_id: Unique run identifier.
            annotator_id: Sanitized annotator ID.
            annotator_name: Original annotator name.
            builder: Results builder instance.
            sample_ids: Ordered sample IDs. All sessions of a store share
                the same tuple.
            created_order: Sequence number given when the session was created.
        """
        self.run_id = run_id
        self.annotator_id = annotator_id
        self.annotator_name = annotator_name
        self.builder = builder
        self.sample_ids = sample_ids
        self.created_order = created_order
        self.last_used = created_order
        self.has_unsaved_changes = False


class SessionStore:
    """Manages annotation sessions backed by HumanAnnotationResultsBuilder."""

    def __init__(
        self,
        eval_task: EvalTask,
        eval_data: EvalData,
        annotations_dir: str,
        max_sessions: int = MAX_SESSIONS,
    ):
        """Initialize session store.

        Args:
            eval_task: Task configuration.
            eval_data: Evaluation data.
            annotations_dir: Directory for saving annotations.
            max_sessions: Maximum number of sessions kept in memory. When the
                store is full, a new session evicts an old one.

        Raises:
            ValueError: If max_sessions is less than 1.
        """
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self._eval_task = eval_task
        self._eval_data = eval_data
        self._annotations_dir = annotations_dir
        self._max_sessions = max_sessions
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()
        self._use_counter = itertools.count()

        id_col = self._eval_data.id_column
        assert id_col is not None
        # One immutable copy of the sample IDs, shared by all sessions.
        self._sample_ids: tuple[str, ...] = tuple(
            str(v) for v in self._eval_data.data[id_col].to_list()
        )
        self._expected_ids: frozenset[str] = frozenset(self._sample_ids)

        os.makedirs(self._annotations_dir, exist_ok=True)

    def _get_session(self, run_id: str) -> _Session | None:
        """Look up a session and record that it was used.

        Callers must hold ``self._lock``.

        Args:
            run_id: Session run ID.

        Returns:
            _Session | None: The session, or None if not found.
        """
        session = self._sessions.get(run_id)
        if session is not None:
            session.last_used = next(self._use_counter)
        return session

    def _flush(self, session: _Session) -> bool:
        """Write unsaved annotations of a session to its auto-save file.

        Callers must hold ``self._lock``.

        Args:
            session: Session to flush.

        Returns:
            bool: True if all annotations of the session are on disk.
        """
        if not session.has_unsaved_changes:
            return True
        try:
            self._auto_save(session)
        except Exception as e:
            self.logger.error(f"Flush of session {session.run_id} failed: {e}")
            return False
        session.has_unsaved_changes = False
        return True

    def _evict_one(self) -> bool:
        """Remove one session to make space for a new session.

        Sessions with no annotations go first, oldest first. Then the least
        recently used annotated session goes. A session is evicted only when
        its annotations are on disk, so its annotator can resume them later.

        Callers must hold ``self._lock``.

        Returns:
            bool: True if a session was evicted. False if no session can be
                evicted safely.
        """
        empty = sorted(
            (s for s in self._sessions.values() if s.builder.completed_count == 0),
            key=lambda s: s.created_order,
        )
        annotated = sorted(
            (s for s in self._sessions.values() if s.builder.completed_count > 0),
            key=lambda s: s.last_used,
        )
        for candidate in empty + annotated:
            if not self._flush(candidate):
                continue
            del self._sessions[candidate.run_id]
            self.logger.info(
                f"Evicted session {candidate.run_id} for annotator "
                f"{candidate.annotator_id!r} (session limit {self._max_sessions})"
            )
            return True
        return False

    def _annotations_path(self, filename: str) -> str:
        """Resolve a filename to a path directly inside annotations_dir.

        Args:
            filename: Name of the file to place in the annotations directory.

        Returns:
            str: Resolved path inside the annotations directory.

        Raises:
            SaveError: If the filename is unsafe or resolves outside
                the annotations directory.
        """
        if (
            filename in ("", ".", "..")
            or "\x00" in filename
            or "/" in filename
            or "\\" in filename
        ):
            raise SaveError("Path is outside the annotations directory", filename)
        base = os.path.realpath(self._annotations_dir)
        filepath = os.path.realpath(os.path.join(base, filename))
        if os.path.normcase(os.path.dirname(filepath)) != os.path.normcase(base):
            raise SaveError("Path is outside the annotations directory", filepath)
        return filepath

    def _find_auto_save(self, annotator_name: str) -> str | None:
        """Find existing auto-save file for annotator.

        The annotator name is matched literally, so a name only ever resumes
        an auto-save that was written for that exact name.

        Args:
            annotator_name: Annotator name to search for.

        Returns:
            str | None: Path to most recent auto-save, or None.
        """
        if not os.path.isdir(self._annotations_dir):
            return None
        annotator_id = _generate_annotator_id(annotator_name)
        pattern = re.compile(
            rf"autosave_{_RUN_ID_PATTERN}_"
            + re.escape(annotator_id)
            + "_"
            + re.escape(annotator_name)
            + r"_data\.parquet"
        )
        matching = [
            os.path.join(self._annotations_dir, entry)
            for entry in os.listdir(self._annotations_dir)
            if pattern.fullmatch(entry)
            and os.path.isfile(os.path.join(self._annotations_dir, entry))
        ]
        if matching:
            return max(matching, key=os.path.getmtime)
        return None

    def _auto_save(self, session: _Session) -> None:
        """Save current annotations to parquet.

        Args:
            session: Session to auto-save.
        """
        results = session.builder._results.copy()
        if not results:
            return
        row_dicts = [row.model_dump() for row in results.values()]
        df = pl.DataFrame(row_dicts)
        filepath = self._annotations_path(
            f"autosave_{session.run_id}_{session.annotator_id}_{session.annotator_name}_data.parquet"
        )
        df.write_parquet(filepath)

    def create_session(self, annotator_name: str) -> CreateSessionResponse:
        """Create or resume an annotation session.

        Args:
            annotator_name: Name of the annotator.

        Returns:
            CreateSessionResponse: Session info.

        Raises:
            SessionLimitError: If the store is full and no session can be
                evicted safely.
        """
        _validate_annotator_name(annotator_name)

        run_id = _generate_run_id()
        annotator_id = _generate_annotator_id(annotator_name)
        sample_ids = self._sample_ids
        required_tasks = self._eval_task.get_required_tasks()

        builder = HumanAnnotationResultsBuilder(
            run_id=run_id,
            annotator_id=annotator_id,
            task_schemas=self._eval_task.task_schemas,
            expected_ids=self._expected_ids,
            required_tasks=required_tasks,
            is_sampled_run=False,
        )

        resumed = False
        annotated_count = 0
        with self._lock:
            while len(self._sessions) >= self._max_sessions:
                if not self._evict_one():
                    raise SessionLimitError(self._max_sessions)

            auto_save_file = self._find_auto_save(annotator_name)
            if auto_save_file:
                try:
                    saved_df = pl.read_parquet(auto_save_file)
                    for row in saved_df.iter_rows(named=True):
                        if row.get("status") == "success":
                            outcomes = {
                                k: v
                                for k, v in row.items()
                                if k in self._eval_task.task_schemas and v is not None
                            }
                            original_id = str(row["original_id"])
                            if original_id in builder._results:
                                del builder._results[original_id]
                            builder.create_success_row(
                                sample_example_id=row["sample_example_id"],
                                original_id=original_id,
                                outcomes=outcomes,
                                annotation_timestamp=row.get("annotation_timestamp"),
                            )
                    resumed = True
                    annotated_count = builder.completed_count
                except Exception as e:
                    self.logger.warning(f"Failed to load auto-save: {e}")

            session = _Session(
                run_id=run_id,
                annotator_id=annotator_id,
                annotator_name=annotator_name,
                builder=builder,
                sample_ids=sample_ids,
                created_order=next(self._use_counter),
            )
            self._sessions[run_id] = session

        return CreateSessionResponse(
            run_id=run_id,
            annotator_id=annotator_id,
            total_samples=len(sample_ids),
            resumed=resumed,
            annotated_count=annotated_count,
        )

    def get_session(self, run_id: str) -> CreateSessionResponse | None:
        """Get session info by run_id.

        Args:
            run_id: Session run ID.

        Returns:
            CreateSessionResponse | None: Session info or None if not found.
        """
        with self._lock:
            session = self._get_session(run_id)
            if session is None:
                return None
            return CreateSessionResponse(
                run_id=session.run_id,
                annotator_id=session.annotator_id,
                total_samples=len(session.sample_ids),
                resumed=False,
                annotated_count=session.builder.completed_count,
            )

    def get_sample(self, run_id: str, index: int) -> SampleResponse:
        """Get sample data at index.

        Args:
            run_id: Session run ID.
            index: Sample index.

        Returns:
            SampleResponse: Sample data.

        Raises:
            KeyError: If session not found.
            IndexError: If index out of bounds.
        """
        with self._lock:
            session = self._get_session(run_id)
            if session is None:
                raise KeyError(f"Session not found: {run_id}")
            if index < 0 or index >= len(session.sample_ids):
                raise IndexError(f"Sample index out of bounds: {index}")

            sample_id = session.sample_ids[index]
            total = len(session.sample_ids)
            previous_annotation = None
            existing = session.builder._results.get(sample_id)
            if existing:
                previous_annotation = {
                    k: getattr(existing, k)
                    for k in self._eval_task.task_schemas
                    if getattr(existing, k, None) is not None
                }

        df = self._eval_data.data
        id_col = self._eval_data.id_column
        assert id_col is not None
        row = df.filter(pl.col(id_col).cast(str) == sample_id)

        prompt_data = None
        if self._eval_task.prompt_columns:
            prompt_data = {
                col: str(row[col][0])
                for col in self._eval_task.prompt_columns
                if col in row.columns
            }
        response_data = {
            col: str(row[col][0])
            for col in self._eval_task.response_columns
            if col in row.columns
        }

        return SampleResponse(
            index=index,
            total=total,
            sample_id=sample_id,
            prompt_data=prompt_data,
            response_data=response_data,
            previous_annotation=previous_annotation,
        )

    def submit_annotation(
        self, run_id: str, sample_index: int, outcomes: dict[str, str | list[str]]
    ) -> SubmitAnnotationResponse:
        """Submit annotation for a sample.

        Args:
            run_id: Session run ID.
            sample_index: Index of sample being annotated.
            outcomes: Task outcomes dict. A multi-label outcome is the full
                ordered vector (list); single-select and free-form are strings.

        Returns:
            SubmitAnnotationResponse: Submission result.

        Raises:
            KeyError: If session not found.
            IndexError: If index out of bounds.
            AnnotationValidationError: If a multi-label value violates its schema.
        """
        with self._lock:
            session = self._get_session(run_id)
            if session is None:
                raise KeyError(f"Session not found: {run_id}")
            if sample_index < 0 or sample_index >= len(session.sample_ids):
                raise IndexError(f"Sample index out of bounds: {sample_index}")

            for task_name, value in outcomes.items():
                schema = self._eval_task.task_schemas.get(task_name)
                if isinstance(schema, MultiLabelSchema):
                    try:
                        schema.validate_value(task_name, value)
                    except ValueError as error:
                        raise AnnotationValidationError(task_name, error) from error

            sample_id = session.sample_ids[sample_index]

            if sample_id in session.builder._results:
                del session.builder._results[sample_id]

            session.builder.create_success_row(
                sample_example_id=f"{session.run_id}_{sample_index}",
                original_id=sample_id,
                outcomes=outcomes,
                annotation_timestamp=datetime.now(),
            )

            session.has_unsaved_changes = True
            auto_saved = False
            try:
                self._auto_save(session)
                auto_saved = True
                session.has_unsaved_changes = False
            except Exception as e:
                self.logger.error(f"Auto-save failed: {e}")

            return SubmitAnnotationResponse(
                success=True,
                annotated_count=session.builder.completed_count,
                auto_saved=auto_saved,
            )

    def get_progress(self, run_id: str) -> ProgressResponse:
        """Get annotation progress.

        Args:
            run_id: Session run ID.

        Returns:
            ProgressResponse: Current progress.

        Raises:
            KeyError: If session not found.
        """
        with self._lock:
            session = self._get_session(run_id)
            if session is None:
                raise KeyError(f"Session not found: {run_id}")

            annotated_ids = set(session.builder._results.keys())
            incomplete = [
                i
                for i, sid in enumerate(session.sample_ids)
                if sid not in annotated_ids
            ]

            return ProgressResponse(
                run_id=run_id,
                annotated_count=session.builder.completed_count,
                total_samples=len(session.sample_ids),
                incomplete_indices=incomplete,
            )

    def export(self, run_id: str, annotator_name: str | None = None) -> ExportResponse:
        """Export completed annotations.

        Args:
            run_id: Session run ID.
            annotator_name: Optional annotator name for file naming. Defaults
                to the session's annotator name.

        Returns:
            ExportResponse: Export result with file paths.

        Raises:
            KeyError: If session not found.
        """
        with self._lock:
            session = self._get_session(run_id)
            if session is None:
                raise KeyError(f"Session not found: {run_id}")

            export_name = (
                session.annotator_name if annotator_name is None else annotator_name
            )
            results = session.builder.complete()

            _validate_annotator_name(export_name)

            metadata_filename = (
                f"{session.run_id}_{session.annotator_id}_{export_name}_metadata.json"
            )
            data_filename = (
                f"{session.run_id}_{session.annotator_id}_{export_name}_data.parquet"
            )

            self._annotations_path(data_filename)
            results.save_state(
                state_file=self._annotations_path(metadata_filename),
                data_format="parquet",
                data_filename=data_filename,
            )

            return ExportResponse(
                metadata_file=metadata_filename,
                data_file=data_filename,
                total_count=results.total_count,
                succeeded_count=results.succeeded_count,
                error_count=results.error_count,
            )
