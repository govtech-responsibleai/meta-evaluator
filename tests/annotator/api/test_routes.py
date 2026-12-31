"""Tests for annotation API routes."""

import ntpath
import os
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from meta_evaluator.annotator.api.app import create_app
from meta_evaluator.annotator.api.routes import export as export_routes
from meta_evaluator.annotator.api.state import SessionStore
from meta_evaluator.data import EvalData
from meta_evaluator.eval_task import EvalTask


@pytest.fixture
def eval_task() -> EvalTask:
    """Test EvalTask.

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
    """Test EvalData.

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
def client(eval_task, eval_data, tmp_path) -> TestClient:
    """Create test client.

    Returns:
        TestClient: FastAPI test client.
    """
    app = create_app(
        eval_task=eval_task,
        eval_data=eval_data,
        annotations_dir=str(tmp_path / "annotations"),
    )
    return TestClient(app)


class TestTaskRoute:
    """Tests for GET /api/task."""

    def test_get_task_config(self, client):
        """Returns task configuration."""
        resp = client.get("/api/task")
        assert resp.status_code == 200
        data = resp.json()
        assert data["task_schemas"]["sentiment"] == ["positive", "negative", "neutral"]
        assert data["prompt_columns"] == ["text"]
        assert data["response_columns"] == ["response"]
        assert "sentiment" in data["required_tasks"]


class TestSessionRoutes:
    """Tests for session endpoints."""

    def test_create_session(self, client):
        """POST /api/session creates session."""
        resp = client.post("/api/session", json={"annotator_name": "Alice"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["run_id"].startswith("annotation_run_")
        assert data["total_samples"] == 3

    def test_create_session_empty_name(self, client):
        """Empty name returns 422."""
        resp = client.post("/api/session", json={"annotator_name": ""})
        assert resp.status_code == 422

    @pytest.mark.parametrize("bad_name", ["../escaped", "a/b", "a\\b", "a\x00b"])
    def test_create_session_invalid_name_characters(self, client, bad_name):
        """Names with path separators or NUL bytes return 422."""
        resp = client.post("/api/session", json={"annotator_name": bad_name})
        assert resp.status_code == 422

    @pytest.mark.parametrize("name", ["a" * 90, "中" * 30], ids=["ascii", "chinese"])
    def test_create_session_accepts_name_at_size_limit(self, client, name):
        """A name of 90 UTF-8 bytes is accepted."""
        resp = client.post("/api/session", json={"annotator_name": name})
        assert resp.status_code == 200

    @pytest.mark.parametrize("name", ["a" * 91, "中" * 31], ids=["ascii", "chinese"])
    def test_create_session_name_over_size_limit(self, client, name):
        """A name of more than 90 UTF-8 bytes returns 422 with a clear message."""
        resp = client.post("/api/session", json={"annotator_name": name})
        assert resp.status_code == 422
        messages = [item["msg"] for item in resp.json()["detail"]]
        assert messages == [
            "Value error, Annotator name is too long. Use a shorter name."
        ]

    def test_get_session(self, client):
        """GET /api/session/{run_id} returns session info."""
        create_resp = client.post("/api/session", json={"annotator_name": "Bob"})
        run_id = create_resp.json()["run_id"]
        resp = client.get(f"/api/session/{run_id}")
        assert resp.status_code == 200
        assert resp.json()["run_id"] == run_id

    def test_get_session_not_found(self, client):
        """Unknown run_id returns 404."""
        resp = client.get("/api/session/nonexistent")
        assert resp.status_code == 404

    def test_create_session_returns_503_when_no_session_can_be_evicted(
        self, eval_task, eval_data, tmp_path, monkeypatch
    ):
        """Full store with unflushable session returns 503."""
        app = create_app(
            eval_task=eval_task,
            eval_data=eval_data,
            annotations_dir=str(tmp_path / "annotations"),
        )
        store = SessionStore(
            eval_task=eval_task,
            eval_data=eval_data,
            annotations_dir=str(tmp_path / "annotations"),
            max_sessions=1,
        )
        app.state.store = store

        def failing_auto_save(session):
            raise OSError("disk full")

        monkeypatch.setattr(store, "_auto_save", failing_auto_save)
        client = TestClient(app)

        create_resp = client.post("/api/session", json={"annotator_name": "Alice"})
        assert create_resp.status_code == 200
        run_id = create_resp.json()["run_id"]
        submit_resp = client.post(
            "/api/annotations",
            json={
                "run_id": run_id,
                "sample_index": 0,
                "outcomes": {"sentiment": "positive", "quality": "high"},
            },
        )
        assert submit_resp.status_code == 200

        resp = client.post("/api/session", json={"annotator_name": "Bob"})
        assert resp.status_code == 503
        assert "Session limit" in resp.json()["detail"]


class TestSampleRoutes:
    """Tests for sample endpoints."""

    def test_get_sample(self, client):
        """GET /api/samples/{index} returns sample data."""
        create_resp = client.post("/api/session", json={"annotator_name": "Carol"})
        run_id = create_resp.json()["run_id"]
        resp = client.get(f"/api/samples/0?run_id={run_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["sample_id"] == "s1"
        assert data["response_data"]["response"] == "Hi"
        assert data["prompt_data"]["text"] == "Hello"

    def test_get_sample_out_of_bounds(self, client):
        """Index beyond total returns 404."""
        create_resp = client.post("/api/session", json={"annotator_name": "Dave"})
        run_id = create_resp.json()["run_id"]
        resp = client.get(f"/api/samples/99?run_id={run_id}")
        assert resp.status_code == 404

    def test_get_sample_no_session(self, client):
        """Missing run_id returns 404."""
        resp = client.get("/api/samples/0?run_id=bad_id")
        assert resp.status_code == 404


class TestAnnotationRoutes:
    """Tests for annotation submission."""

    def test_submit_annotation(self, client):
        """POST /api/annotations submits successfully."""
        create_resp = client.post("/api/session", json={"annotator_name": "Eve"})
        run_id = create_resp.json()["run_id"]
        resp = client.post(
            "/api/annotations",
            json={
                "run_id": run_id,
                "sample_index": 0,
                "outcomes": {"sentiment": "positive", "quality": "high"},
            },
        )
        assert resp.status_code == 200
        assert resp.json()["success"] is True
        assert resp.json()["annotated_count"] == 1

    def test_submit_invalid_session(self, client):
        """Unknown run_id returns 404."""
        resp = client.post(
            "/api/annotations",
            json={
                "run_id": "bad",
                "sample_index": 0,
                "outcomes": {"sentiment": "positive", "quality": "high"},
            },
        )
        assert resp.status_code == 404

    def test_get_progress(self, client):
        """GET /api/progress returns correct counts."""
        create_resp = client.post("/api/session", json={"annotator_name": "Frank"})
        run_id = create_resp.json()["run_id"]
        client.post(
            "/api/annotations",
            json={
                "run_id": run_id,
                "sample_index": 0,
                "outcomes": {"sentiment": "positive", "quality": "high"},
            },
        )
        resp = client.get(f"/api/progress?run_id={run_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["annotated_count"] == 1
        assert data["total_samples"] == 3


class TestExportRoutes:
    """Tests for export endpoints."""

    def test_export_all_annotated(self, client, tmp_path):
        """POST /api/export produces files."""
        create_resp = client.post("/api/session", json={"annotator_name": "Grace"})
        run_id = create_resp.json()["run_id"]
        for i in range(3):
            client.post(
                "/api/annotations",
                json={
                    "run_id": run_id,
                    "sample_index": i,
                    "outcomes": {"sentiment": "positive", "quality": "high"},
                },
            )
        resp = client.post("/api/export", json={"run_id": run_id})
        assert resp.status_code == 200
        data = resp.json()
        assert data["succeeded_count"] == 3
        annotations_dir = tmp_path / "annotations"
        assert os.path.exists(str(annotations_dir / data["metadata_file"]))
        assert os.path.exists(str(annotations_dir / data["data_file"]))

    def test_export_invalid_session(self, client):
        """Export unknown session returns 404."""
        resp = client.post("/api/export", json={"run_id": "bad"})
        assert resp.status_code == 404

    def test_download_file(self, client, tmp_path):
        """GET /api/export/download/{filename} returns file."""
        create_resp = client.post("/api/session", json={"annotator_name": "Hank"})
        run_id = create_resp.json()["run_id"]
        for i in range(3):
            client.post(
                "/api/annotations",
                json={
                    "run_id": run_id,
                    "sample_index": i,
                    "outcomes": {"sentiment": "positive", "quality": "high"},
                },
            )
        export_resp = client.post("/api/export", json={"run_id": run_id})
        data_file = export_resp.json()["data_file"]
        resp = client.get(f"/api/export/download/{data_file}")
        assert resp.status_code == 200


def _download_request(annotations_dir: Any) -> Any:
    """Build a minimal request object for calling download_file directly.

    Args:
        annotations_dir: Path to the annotations directory.

    Returns:
        Any: Object with app.state.store._annotations_dir set.
    """
    store = SimpleNamespace(_annotations_dir=str(annotations_dir))
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(store=store)))


def _refuse_file_response(*args: Any, **kwargs: Any) -> Any:
    """Fail the test if download_file tries to serve a file.

    Args:
        *args: Ignored positional arguments.
        **kwargs: Ignored keyword arguments.

    Raises:
        AssertionError: Always, because the path must be refused.
    """
    raise AssertionError("download_file must not serve this path")


class TestDownloadContainment:
    """Tests that download_file serves only files inside annotations_dir."""

    @pytest.mark.parametrize(
        "filename",
        [
            "",
            ".",
            "..",
            "a\x00b",
            "../outside.txt",
            "..\\outside.txt",
            "sub/file.txt",
            "sub\\file.txt",
            "C:\\Windows\\win.ini",
        ],
    )
    def test_download_refuses_special_and_separator_names(
        self, tmp_path, monkeypatch, filename
    ):
        """Empty, dot, dot-dot, NUL, and separator names return 404."""
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        monkeypatch.setattr(export_routes, "FileResponse", _refuse_file_response)
        with pytest.raises(HTTPException) as exc_info:
            export_routes.download_file(filename, _download_request(annotations_dir))
        assert exc_info.value.status_code == 404

    def test_download_refuses_drive_qualified_name(self, tmp_path, monkeypatch):
        """Drive-qualified names return 404 under Windows drive parsing rules."""
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        monkeypatch.setattr(export_routes.os.path, "splitdrive", ntpath.splitdrive)
        monkeypatch.setattr(export_routes, "FileResponse", _refuse_file_response)
        with pytest.raises(HTTPException) as exc_info:
            export_routes.download_file(
                "C:outside.txt", _download_request(annotations_dir)
            )
        assert exc_info.value.status_code == 404

    def test_download_refuses_symlink_outside_dir(self, tmp_path, monkeypatch):
        """A symlink that resolves outside annotations_dir returns 404."""
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        outside = tmp_path / "outside.txt"
        outside.write_text("secret")
        try:
            (annotations_dir / "link.txt").symlink_to(outside)
        except OSError:
            pytest.skip("Symlinks are not available on this system")
        monkeypatch.setattr(export_routes, "FileResponse", _refuse_file_response)
        with pytest.raises(HTTPException) as exc_info:
            export_routes.download_file("link.txt", _download_request(annotations_dir))
        assert exc_info.value.status_code == 404

    def test_download_refuses_subdirectory(self, tmp_path, monkeypatch):
        """A subdirectory name inside annotations_dir returns 404."""
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        (annotations_dir / "subdir").mkdir()
        monkeypatch.setattr(export_routes, "FileResponse", _refuse_file_response)
        with pytest.raises(HTTPException) as exc_info:
            export_routes.download_file("subdir", _download_request(annotations_dir))
        assert exc_info.value.status_code == 404
