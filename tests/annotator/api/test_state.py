"""Tests for annotation API session state manager."""

import os
from concurrent.futures import ThreadPoolExecutor

import polars as pl
import pytest

from meta_evaluator.annotator.api.state import MAX_SESSIONS, SessionStore
from meta_evaluator.annotator.exceptions import (
    AnnotatorNameTooLongError,
    SaveError,
    SessionLimitError,
)
from meta_evaluator.data import EvalData
from meta_evaluator.eval_task import EvalTask


@pytest.fixture
def eval_task() -> EvalTask:
    """Create test EvalTask.

    Returns:
        EvalTask: A configured evaluation task.
    """
    return EvalTask(
        task_schemas={
            "sentiment": ["positive", "negative", "neutral"],
            "quality": ["high", "medium", "low"],
        },
        prompt_columns=["text"],
        response_columns=["response"],
        answering_method="structured",
    )


@pytest.fixture
def eval_data() -> EvalData:
    """Create test EvalData.

    Returns:
        EvalData: A test dataset.
    """
    df = pl.DataFrame(
        {
            "id": ["s1", "s2", "s3"],
            "text": ["Hello", "World", "Test"],
            "response": ["Hi", "Earth", "Check"],
        }
    )
    return EvalData(name="test", data=df, id_column="id")


@pytest.fixture
def store(eval_task, eval_data, tmp_path) -> SessionStore:
    """Create a SessionStore instance.

    Returns:
        SessionStore: A configured session store.
    """
    return SessionStore(
        eval_task=eval_task,
        eval_data=eval_data,
        annotations_dir=str(tmp_path / "annotations"),
    )


class TestCreateSession:
    """Tests for session creation."""

    def test_create_session_returns_run_id(self, store):
        """Creating session returns valid run_id."""
        info = store.create_session("Alice")
        assert info.run_id.startswith("annotation_run_")
        assert info.annotator_id == "alice"
        assert info.total_samples == 3
        assert info.resumed is False

    def test_create_session_empty_name_raises(self, store):
        """Empty name raises ValueError."""
        with pytest.raises(ValueError):
            store.create_session("")

    def test_create_session_whitespace_name_raises(self, store):
        """Whitespace-only name raises ValueError."""
        with pytest.raises(ValueError):
            store.create_session("   ")

    @pytest.mark.parametrize(
        "bad_name", ["../escaped", "a/b", "a\\b", "..\\escaped", "a\x00b"]
    )
    def test_create_session_invalid_characters_raises(self, store, bad_name):
        """Names with path separators or NUL bytes raise ValueError."""
        with pytest.raises(ValueError):
            store.create_session(bad_name)

    @pytest.mark.parametrize(
        "name",
        ["a" * 90, "1" + "a" * 89, "中" * 30],
        ids=["ascii", "ascii_with_user_prefix", "chinese"],
    )
    def test_name_at_size_limit_is_accepted_and_auto_saves(self, store, tmp_path, name):
        """A name of 90 UTF-8 bytes is accepted and its auto-save is written."""
        session = store.create_session(name)
        result = store.submit_annotation(
            run_id=session.run_id,
            sample_index=0,
            outcomes={"sentiment": "positive", "quality": "high"},
        )
        assert result.auto_saved is True
        annotations_dir = tmp_path / "annotations"
        assert len(list(annotations_dir.glob("autosave_*.parquet"))) == 1

    @pytest.mark.parametrize("name", ["a" * 91, "中" * 31], ids=["ascii", "chinese"])
    def test_name_over_size_limit_raises(self, store, name):
        """A name of more than 90 UTF-8 bytes is refused."""
        with pytest.raises(
            AnnotatorNameTooLongError,
            match=r"^Annotator name is too long\. Use a shorter name\.$",
        ):
            store.create_session(name)

    def test_sessions_share_sample_ids(self, store):
        """All sessions share one immutable copy of the sample IDs."""
        first = store._sessions[store.create_session("Alice").run_id]
        second = store._sessions[store.create_session("Bob").run_id]
        assert isinstance(first.sample_ids, tuple)
        assert first.sample_ids is second.sample_ids
        assert first.builder._expected_ids is second.builder._expected_ids


class TestSessionLimit:
    """Tests for the cap on the number of sessions in memory."""

    def test_default_session_limit(self, store):
        """A store keeps up to MAX_SESSIONS sessions by default."""
        assert MAX_SESSIONS == 1000
        assert store._max_sessions == MAX_SESSIONS

    def test_session_limit_must_be_positive(self, eval_task, eval_data, tmp_path):
        """A session limit of less than 1 is refused."""
        with pytest.raises(ValueError):
            SessionStore(
                eval_task=eval_task,
                eval_data=eval_data,
                annotations_dir=str(tmp_path / "annotations"),
                max_sessions=0,
            )

    def test_store_never_holds_more_than_limit(self, capped_session_store):
        """Creating more sessions than the limit keeps the count at the limit."""
        for i in range(5):
            capped_session_store.create_session(f"user{i}")
        assert len(capped_session_store._sessions) == 2

    def test_never_annotated_sessions_are_evicted_first(
        self, capped_session_store, complete_annotator_outcomes
    ):
        """A full store evicts the oldest session with no saved annotation."""
        store = capped_session_store
        annotated = store.create_session("Alice").run_id
        store.submit_annotation(annotated, 0, complete_annotator_outcomes)
        empty = store.create_session("Bob").run_id
        store.get_progress(empty)

        newest = store.create_session("Carol").run_id

        assert set(store._sessions) == {annotated, newest}

    def test_least_recently_used_session_is_evicted_when_all_annotated(
        self, capped_session_store, complete_annotator_outcomes
    ):
        """If every session has saved annotations, the least recently used goes."""
        store = capped_session_store
        first = store.create_session("Alice").run_id
        store.submit_annotation(first, 0, complete_annotator_outcomes)
        second = store.create_session("Bob").run_id
        store.submit_annotation(second, 0, complete_annotator_outcomes)
        store.get_sample(first, 0)

        newest = store.create_session("Carol").run_id

        assert set(store._sessions) == {first, newest}

    def test_evicted_annotator_resumes_saved_annotations(
        self, capped_session_store, complete_annotator_outcomes
    ):
        """An evicted annotator gets their saved annotations back by name."""
        store = capped_session_store
        alice = store.create_session("Alice").run_id
        store.submit_annotation(alice, 1, complete_annotator_outcomes)
        bob = store.create_session("Bob").run_id
        store.submit_annotation(bob, 0, complete_annotator_outcomes)
        store.create_session("Carol")

        with pytest.raises(KeyError):
            store.get_progress(alice)

        resumed = store.create_session("Alice")
        assert resumed.resumed is True
        assert resumed.annotated_count == 1
        sample = store.get_sample(resumed.run_id, 1)
        assert sample.previous_annotation == complete_annotator_outcomes

    def test_eviction_writes_unsaved_annotations_to_disk(
        self, capped_session_store, complete_annotator_outcomes, monkeypatch
    ):
        """Eviction saves annotations that the auto-save could not write."""
        store = capped_session_store
        alice = store.create_session("Alice").run_id
        original_auto_save = store._auto_save

        def failing_auto_save(session):
            raise OSError("disk full")

        monkeypatch.setattr(store, "_auto_save", failing_auto_save)
        result = store.submit_annotation(alice, 0, complete_annotator_outcomes)
        assert result.auto_saved is False
        monkeypatch.setattr(store, "_auto_save", original_auto_save)

        bob = store.create_session("Bob").run_id
        store.submit_annotation(bob, 0, complete_annotator_outcomes)
        store.create_session("Carol")

        assert alice not in store._sessions
        resumed = store.create_session("Alice")
        assert resumed.resumed is True
        assert resumed.annotated_count == 1

    def test_unsaved_annotated_session_not_evicted_before_empty_session(
        self, capped_session_store, complete_annotator_outcomes, monkeypatch
    ):
        """An annotated session with failed auto-save is kept ahead of an empty one."""
        store = capped_session_store
        alice = store.create_session("Alice").run_id
        original_auto_save = store._auto_save

        def failing_auto_save(session):
            raise OSError("disk full")

        monkeypatch.setattr(store, "_auto_save", failing_auto_save)
        result = store.submit_annotation(alice, 0, complete_annotator_outcomes)
        assert result.auto_saved is False
        monkeypatch.setattr(store, "_auto_save", original_auto_save)

        bob = store.create_session("Bob").run_id
        carol = store.create_session("Carol").run_id

        assert bob not in store._sessions
        assert set(store._sessions) == {alice, carol}

    def test_resumed_session_not_evicted_before_empty_session(
        self, capped_session_store, complete_annotator_outcomes
    ):
        """A resumed session counts as annotated and is kept ahead of an empty one."""
        store = capped_session_store
        alice = store.create_session("Alice").run_id
        store.submit_annotation(alice, 0, complete_annotator_outcomes)
        bob = store.create_session("Bob").run_id
        store.submit_annotation(bob, 0, complete_annotator_outcomes)
        store.create_session("Carol")

        resumed = store.create_session("Alice")
        assert resumed.resumed is True
        assert resumed.annotated_count == 1

        dave = store.create_session("Dave").run_id
        eve = store.create_session("Eve").run_id

        assert dave not in store._sessions
        assert set(store._sessions) == {resumed.run_id, eve}

    def test_resumed_session_uses_lru_order(
        self, capped_session_store, complete_annotator_outcomes
    ):
        """Reading a sample in a resumed session keeps it ahead of an older session."""
        store = capped_session_store
        alice = store.create_session("Alice").run_id
        store.submit_annotation(alice, 0, complete_annotator_outcomes)
        bob = store.create_session("Bob").run_id
        store.submit_annotation(bob, 0, complete_annotator_outcomes)
        # Evict Alice, annotate Carol, then resume Alice (which evicts Bob).
        carol = store.create_session("Carol").run_id
        store.submit_annotation(carol, 0, complete_annotator_outcomes)
        resumed = store.create_session("Alice")
        assert resumed.resumed is True
        assert carol in store._sessions
        # Touch Carol so resumed Alice is LRU, then touch Alice so Carol is LRU.
        store.get_sample(carol, 0)
        store.get_sample(resumed.run_id, 0)

        dave = store.create_session("Dave").run_id

        assert carol not in store._sessions
        assert set(store._sessions) == {resumed.run_id, dave}

    def test_concurrent_eviction_and_submission_safe(
        self, capped_session_store, complete_annotator_outcomes
    ):
        """Concurrent session creation, eviction, reads, and writes stay consistent."""
        store = capped_session_store
        annotations_dir = store._annotations_dir
        num_samples = len(store._sample_ids)

        def worker(worker_id: int) -> None:
            for step in range(10):
                sample_index = step % num_samples
                info = store.create_session(f"user_{worker_id}_{step % 2}")
                try:
                    store.submit_annotation(
                        info.run_id, sample_index, complete_annotator_outcomes
                    )
                    store.get_sample(info.run_id, sample_index)
                    store.get_progress(info.run_id)
                except KeyError:
                    pass

        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = [executor.submit(worker, i) for i in range(6)]
            for future in futures:
                future.result()

        assert len(store._sessions) <= store._max_sessions
        for entry in os.listdir(annotations_dir):
            if entry.endswith(".parquet"):
                df = pl.read_parquet(os.path.join(annotations_dir, entry))
                assert len(df) >= 1

    def test_full_store_refuses_new_session_if_no_session_can_be_saved(
        self, capped_session_store, complete_annotator_outcomes, monkeypatch
    ):
        """A session whose annotations cannot be saved is never evicted."""
        store = capped_session_store

        def failing_auto_save(session):
            raise OSError("disk full")

        monkeypatch.setattr(store, "_auto_save", failing_auto_save)
        kept = set()
        for name in ("Alice", "Bob"):
            run_id = store.create_session(name).run_id
            store.submit_annotation(run_id, 0, complete_annotator_outcomes)
            kept.add(run_id)

        with pytest.raises(SessionLimitError):
            store.create_session("Carol")
        assert set(store._sessions) == kept


class TestGetSession:
    """Tests for session retrieval."""

    def test_get_existing_session(self, store):
        """Can retrieve session by run_id."""
        created = store.create_session("Bob")
        retrieved = store.get_session(created.run_id)
        assert retrieved is not None
        assert retrieved.run_id == created.run_id

    def test_get_nonexistent_session_returns_none(self, store):
        """Unknown run_id returns None."""
        result = store.get_session("nonexistent_run_id")
        assert result is None


class TestSubmitAnnotation:
    """Tests for annotation submission."""

    def test_submit_valid_annotation(self, store):
        """Submitting with all required fields succeeds."""
        session = store.create_session("Carol")
        result = store.submit_annotation(
            run_id=session.run_id,
            sample_index=0,
            outcomes={"sentiment": "positive", "quality": "high"},
        )
        assert result.success is True
        assert result.annotated_count == 1
        assert result.auto_saved is True

    def test_submit_updates_progress(self, store):
        """Annotation count increases after submit."""
        session = store.create_session("Dave")
        store.submit_annotation(
            run_id=session.run_id,
            sample_index=0,
            outcomes={"sentiment": "positive", "quality": "high"},
        )
        progress = store.get_progress(session.run_id)
        assert progress.annotated_count == 1
        assert 0 not in progress.incomplete_indices

    def test_submit_invalid_run_id_raises(self, store):
        """Submitting to unknown session raises KeyError."""
        with pytest.raises(KeyError):
            store.submit_annotation(
                run_id="bad_id",
                sample_index=0,
                outcomes={"sentiment": "positive", "quality": "high"},
            )

    def test_submit_out_of_bounds_index_raises(self, store):
        """Index beyond total samples raises IndexError."""
        session = store.create_session("Eve")
        with pytest.raises(IndexError):
            store.submit_annotation(
                run_id=session.run_id,
                sample_index=99,
                outcomes={"sentiment": "positive", "quality": "high"},
            )

    def test_resubmit_overwrites_previous(self, store):
        """Re-submitting same index overwrites previous annotation."""
        session = store.create_session("Frank")
        store.submit_annotation(
            run_id=session.run_id,
            sample_index=0,
            outcomes={"sentiment": "positive", "quality": "high"},
        )
        store.submit_annotation(
            run_id=session.run_id,
            sample_index=0,
            outcomes={"sentiment": "negative", "quality": "low"},
        )
        progress = store.get_progress(session.run_id)
        assert progress.annotated_count == 1


class TestAutoSave:
    """Tests for auto-save functionality."""

    def test_auto_save_creates_parquet(self, store, tmp_path):
        """Auto-save writes parquet file after annotation."""
        session = store.create_session("Grace")
        store.submit_annotation(
            run_id=session.run_id,
            sample_index=0,
            outcomes={"sentiment": "positive", "quality": "high"},
        )
        annotations_dir = tmp_path / "annotations"
        parquet_files = list(annotations_dir.glob("autosave_*.parquet"))
        assert len(parquet_files) == 1

    def test_resume_from_auto_save(self, store, eval_task, eval_data, tmp_path):
        """Creating session with same name resumes from auto-save."""
        session = store.create_session("Hank")
        store.submit_annotation(
            run_id=session.run_id,
            sample_index=0,
            outcomes={"sentiment": "positive", "quality": "high"},
        )
        store2 = SessionStore(
            eval_task=eval_task,
            eval_data=eval_data,
            annotations_dir=str(tmp_path / "annotations"),
        )
        resumed = store2.create_session("Hank")
        assert resumed.resumed is True
        assert resumed.annotated_count == 1

    @pytest.mark.parametrize("other_name", ["*", "H*", "[H]ank", "?ank"])
    def test_resume_matches_annotator_name_literally(
        self, store, eval_task, eval_data, tmp_path, other_name
    ):
        """A name resumes only the auto-save written for that exact name."""
        session = store.create_session("Hank")
        store.submit_annotation(
            run_id=session.run_id,
            sample_index=0,
            outcomes={"sentiment": "positive", "quality": "high"},
        )
        store2 = SessionStore(
            eval_task=eval_task,
            eval_data=eval_data,
            annotations_dir=str(tmp_path / "annotations"),
        )
        other = store2.create_session(other_name)
        assert other.resumed is False
        assert other.annotated_count == 0
        sample = store2.get_sample(other.run_id, 0)
        assert sample.previous_annotation is None


class TestGetProgress:
    """Tests for progress tracking."""

    def test_initial_progress(self, store):
        """Fresh session shows zero progress."""
        session = store.create_session("Iris")
        progress = store.get_progress(session.run_id)
        assert progress.annotated_count == 0
        assert progress.total_samples == 3
        assert progress.incomplete_indices == [0, 1, 2]

    def test_progress_after_annotations(self, store):
        """Progress updates after annotations."""
        session = store.create_session("Jake")
        store.submit_annotation(
            run_id=session.run_id,
            sample_index=1,
            outcomes={"sentiment": "negative", "quality": "low"},
        )
        progress = store.get_progress(session.run_id)
        assert progress.annotated_count == 1
        assert 1 not in progress.incomplete_indices
        assert 0 in progress.incomplete_indices


class TestExport:
    """Tests for export functionality."""

    def test_export_creates_files(self, store, tmp_path):
        """Export produces metadata JSON and data parquet."""
        session = store.create_session("Kate")
        for i in range(3):
            store.submit_annotation(
                run_id=session.run_id,
                sample_index=i,
                outcomes={"sentiment": "positive", "quality": "high"},
            )
        result = store.export(session.run_id, "Kate")
        annotations_dir = tmp_path / "annotations"
        assert os.path.exists(str(annotations_dir / result.metadata_file))
        assert os.path.exists(str(annotations_dir / result.data_file))
        assert result.total_count == 3
        assert result.succeeded_count == 3

    def test_export_invalid_session_raises(self, store):
        """Export with unknown run_id raises KeyError."""
        with pytest.raises(KeyError):
            store.export("bad_id", "Nobody")

    @pytest.mark.parametrize("bad_name", ["../../escaped", "a/b", "a\\b", "a\x00b"])
    def test_export_rejects_invalid_annotator_name(self, store, bad_name):
        """Export rejects annotator names containing separators or NUL bytes."""
        session = store.create_session("Kate")
        for i in range(3):
            store.submit_annotation(
                run_id=session.run_id,
                sample_index=i,
                outcomes={"sentiment": "positive", "quality": "high"},
            )
        with pytest.raises(ValueError):
            store.export(session.run_id, bad_name)

    @pytest.mark.parametrize(
        "bad_path", ["../escaped.json", "..\\escaped.json", "a\x00b"]
    )
    def test_annotations_path_outside_dir_raises(self, store, bad_path):
        """Unsafe filenames or paths leaving annotations_dir raise SaveError."""
        with pytest.raises(SaveError):
            store._annotations_path(bad_path)

    def test_annotations_path_symlink_outside_dir_raises(self, store, tmp_path):
        """A symlink inside annotations_dir pointing outside raises SaveError."""
        annotations_dir = tmp_path / "annotations"
        outside = tmp_path / "outside.json"
        outside.write_text("{}")
        try:
            (annotations_dir / "link.json").symlink_to(outside)
        except OSError:
            pytest.skip("Symlinks are not available on this system")
        with pytest.raises(SaveError):
            store._annotations_path("link.json")


class TestGetSample:
    """Tests for sample retrieval."""

    def test_get_sample_valid_index(self, store):
        """Get sample at valid index returns correct data."""
        session = store.create_session("Leo")
        sample = store.get_sample(session.run_id, 0)
        assert sample.index == 0
        assert sample.total == 3
        assert sample.sample_id == "s1"
        assert sample.response_data == {"response": "Hi"}
        assert sample.prompt_data == {"text": "Hello"}

    def test_get_sample_out_of_bounds(self, store):
        """Get sample beyond total raises IndexError."""
        session = store.create_session("Mia")
        with pytest.raises(IndexError):
            store.get_sample(session.run_id, 99)

    def test_get_sample_negative_index(self, store):
        """Negative index raises IndexError."""
        session = store.create_session("Ned")
        with pytest.raises(IndexError):
            store.get_sample(session.run_id, -1)

    def test_get_sample_with_previous_annotation(self, store):
        """Sample returns previous annotation if exists."""
        session = store.create_session("Olivia")
        store.submit_annotation(
            run_id=session.run_id,
            sample_index=0,
            outcomes={"sentiment": "positive", "quality": "high"},
        )
        sample = store.get_sample(session.run_id, 0)
        assert sample.previous_annotation == {
            "sentiment": "positive",
            "quality": "high",
        }
