"""Tests for annotation launcher."""

import logging
from unittest.mock import patch

import polars as pl
import pytest
from fastapi.testclient import TestClient

from meta_evaluator.annotator.launcher import AnnotationLauncher
from meta_evaluator.data import EvalData
from meta_evaluator.eval_task import EvalTask


@pytest.fixture
def eval_task() -> EvalTask:
    """Test EvalTask.

    Returns:
        EvalTask: A configured evaluation task.
    """
    return EvalTask(
        task_schemas={"sentiment": ["positive", "negative"]},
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
    df = pl.DataFrame({"id": ["1"], "text": ["Hi"], "response": ["Hello"]})
    return EvalData(name="test", data=df, id_column="id")


class TestAnnotationLauncher:
    """Tests for AnnotationLauncher."""

    def test_init_creates_annotations_dir(self, eval_task, eval_data, tmp_path):
        """Launcher creates annotations directory if missing."""
        annotations_dir = str(tmp_path / "new_dir")
        AnnotationLauncher(
            eval_data=eval_data,
            eval_task=eval_task,
            annotations_dir=annotations_dir,
        )
        assert (tmp_path / "new_dir").exists()

    def test_port_occupied_finds_next(self, eval_task, eval_data, tmp_path):
        """Finds next available port when requested port is occupied."""
        launcher = AnnotationLauncher(
            eval_data=eval_data,
            eval_task=eval_task,
            annotations_dir=str(tmp_path),
            port=9999,
        )
        with (
            patch.object(
                launcher,
                "_is_port_occupied",
                side_effect=lambda port=None: (port or launcher.port) == 9999,
            ),
            patch("meta_evaluator.annotator.launcher.launcher.uvicorn.run") as mock_run,
        ):
            launcher.launch()
            mock_run.assert_called_once()
            assert mock_run.call_args[1]["port"] == 10000

    def test_launch_calls_uvicorn(self, eval_task, eval_data, tmp_path):
        """Launch starts uvicorn with correct arguments."""
        launcher = AnnotationLauncher(
            eval_data=eval_data,
            eval_task=eval_task,
            annotations_dir=str(tmp_path),
            port=9999,
        )
        with patch(
            "meta_evaluator.annotator.launcher.launcher.uvicorn.run"
        ) as mock_run:
            launcher.launch()
            mock_run.assert_called_once()
            call_kwargs = mock_run.call_args[1]
            assert call_kwargs["port"] == 9999
            assert call_kwargs["host"] == "127.0.0.1"

    def test_launch_binds_given_host(self, eval_task, eval_data, tmp_path):
        """Launch binds uvicorn to the host that the caller passes."""
        launcher = AnnotationLauncher(
            eval_data=eval_data,
            eval_task=eval_task,
            annotations_dir=str(tmp_path),
            port=9999,
            host="0.0.0.0",
        )
        with patch(
            "meta_evaluator.annotator.launcher.launcher.uvicorn.run"
        ) as mock_run:
            launcher.launch()
            mock_run.assert_called_once()
            assert mock_run.call_args[1]["host"] == "0.0.0.0"

    def test_ngrok_launch_binds_loopback(self, eval_task, eval_data, tmp_path):
        """With ngrok, the server binds to 127.0.0.1 whatever host is given."""
        launcher = AnnotationLauncher(
            eval_data=eval_data,
            eval_task=eval_task,
            annotations_dir=str(tmp_path),
            port=9999,
            host="0.0.0.0",
        )
        with (
            patch.object(launcher, "_is_port_occupied", return_value=False),
            patch("threading.Thread") as mock_thread,
            patch(
                "meta_evaluator.annotator.launcher.launcher.subprocess.Popen"
            ) as mock_popen,
            patch("meta_evaluator.annotator.launcher.launcher.time.sleep"),
        ):
            launcher.launch(use_ngrok=True)
            mock_thread.assert_called_once()
            thread_kwargs = mock_thread.call_args[1]["kwargs"]
            assert thread_kwargs["host"] == "127.0.0.1"
            assert thread_kwargs["port"] == 9999
            mock_popen.assert_called_once_with(["ngrok", "http", "9999"])

    def test_traffic_policy_without_ngrok_raises(self, eval_task, eval_data, tmp_path):
        """Traffic policy without ngrok raises ValueError."""
        launcher = AnnotationLauncher(
            eval_data=eval_data,
            eval_task=eval_task,
            annotations_dir=str(tmp_path),
        )
        with pytest.raises(ValueError):
            launcher.launch(traffic_policy_file="policy.yml")


class TestAnnotationLauncherHostCheck:
    """Tests for the Host header check that stops DNS rebinding."""

    @staticmethod
    def _status_for(app, host_header: str) -> int:
        """Send GET /api/task with the given Host header.

        Returns:
            int: The HTTP status code of the response.
        """
        with TestClient(app) as client:
            return client.get("/api/task", headers={"Host": host_header}).status_code

    def test_loopback_refuses_untrusted_host(self, make_launcher):
        """With the default loopback bind, an unknown Host header gets HTTP 400."""
        app = make_launcher().build_app()
        assert self._status_for(app, "evil.example") == 400
        assert self._status_for(app, "evil.example:8000") == 400

    @pytest.mark.parametrize("host_header", ["localhost", "127.0.0.1:8000"])
    def test_loopback_accepts_local_hosts(self, make_launcher, host_header):
        """With the default loopback bind, localhost and 127.0.0.1 are accepted."""
        app = make_launcher().build_app()
        assert self._status_for(app, host_header) == 200

    @pytest.mark.parametrize(
        "host_header",
        [
            "abc123.ngrok-free.app",
            "abc123.ngrok-free.dev",
            "abc123.ngrok.app",
            "abc123.ngrok.dev",
            "abc123.ngrok.io",
            "localhost",
        ],
    )
    def test_ngrok_accepts_ngrok_domains(self, make_launcher, host_header):
        """In ngrok mode, the ngrok domains and localhost are accepted."""
        app = make_launcher().build_app(use_ngrok=True)
        assert self._status_for(app, host_header) == 200

    def test_ngrok_refuses_untrusted_host(self, make_launcher):
        """In ngrok mode, a Host header outside the allow-list gets HTTP 400."""
        app = make_launcher(host="0.0.0.0").build_app(use_ngrok=True)
        assert self._status_for(app, "evil.example") == 400

    def test_ngrok_domains_refused_without_ngrok(self, make_launcher):
        """Without ngrok, the ngrok domains are not in the allow-list."""
        app = make_launcher().build_app()
        assert self._status_for(app, "abc123.ngrok-free.app") == 400

    @pytest.mark.parametrize("bind_host", ["127.0.0.1", "0.0.0.0"])
    def test_custom_allowed_hosts_accepted(self, make_launcher, bind_host):
        """Hosts in allowed_hosts are accepted and other hosts are refused."""
        app = make_launcher(
            host=bind_host,
            allowed_hosts=["annotate.example.com", "*.internal.example"],
        ).build_app()
        assert self._status_for(app, "annotate.example.com") == 200
        assert self._status_for(app, "team.internal.example:8000") == 200
        assert self._status_for(app, "localhost") == 200
        assert self._status_for(app, "evil.example") == 400

    @pytest.mark.parametrize(
        "bad_host",
        [
            "annotate.example.com:8000",
            "https://annotate.example.com",
            "http://localhost:8000",
            "",
        ],
    )
    def test_invalid_allowed_hosts_raises(self, make_launcher, bad_host):
        """Entries that are empty or include a scheme or port raise ValueError."""
        with pytest.raises(ValueError):
            make_launcher(allowed_hosts=[bad_host])

    def test_all_interfaces_without_allowed_hosts_accepts_any_host(
        self, make_launcher, caplog
    ):
        """Binding to 0.0.0.0 without allowed_hosts accepts every host and warns."""
        with caplog.at_level(
            logging.WARNING, logger="meta_evaluator.annotator.launcher.launcher"
        ):
            app = make_launcher(host="0.0.0.0").build_app()
        assert self._status_for(app, "evil.example") == 200
        assert "DNS rebinding protection is off" in caplog.text
        assert "allowed_hosts" in caplog.text

    def test_launch_serves_app_with_host_check(self, make_launcher):
        """The app that launch passes to uvicorn has the Host header check."""
        launcher = make_launcher(port=9999)
        with (
            patch.object(launcher, "_is_port_occupied", return_value=False),
            patch("meta_evaluator.annotator.launcher.launcher.uvicorn.run") as mock_run,
        ):
            launcher.launch()
        app = mock_run.call_args[0][0]
        assert self._status_for(app, "evil.example") == 400
