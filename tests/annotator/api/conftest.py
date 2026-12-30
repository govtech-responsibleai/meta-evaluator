"""Fixtures for annotation API testing."""

import pytest

from meta_evaluator.annotator.api.state import SessionStore


@pytest.fixture
def capped_session_store(
    annotator_eval_task, annotator_eval_data, temp_annotations_dir
) -> SessionStore:
    """Provide a SessionStore that keeps at most two sessions in memory.

    Use it to test session eviction without creating many sessions.

    Returns:
        SessionStore: A session store with max_sessions set to 2.
    """
    return SessionStore(
        eval_task=annotator_eval_task,
        eval_data=annotator_eval_data,
        annotations_dir=temp_annotations_dir,
        max_sessions=2,
    )


@pytest.fixture
def complete_annotator_outcomes() -> dict[str, str]:
    """Provide outcomes that answer every task of annotator_eval_task.

    Returns:
        dict[str, str]: Task outcomes for one sample.
    """
    return {"sentiment": "positive", "quality": "high", "comments": "ok"}
