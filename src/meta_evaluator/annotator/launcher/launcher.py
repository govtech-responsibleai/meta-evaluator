"""Launcher for the annotation interface."""

import logging
import os
import socket
import subprocess
import time

import uvicorn
from fastapi import FastAPI
from starlette.middleware.trustedhost import TrustedHostMiddleware

from meta_evaluator.annotator.api.app import create_app
from meta_evaluator.data import EvalData
from meta_evaluator.eval_task import EvalTask

logger = logging.getLogger(__name__)

_DEFAULT_PORT = 8000
_DEFAULT_HOST = "127.0.0.1"
_NGROK_HOST = "127.0.0.1"
_LOOPBACK_BIND_HOSTS = frozenset({"127.0.0.1", "localhost"})
_LOOPBACK_HOST_HEADERS = ("localhost", "127.0.0.1")
_NGROK_HOST_HEADERS = (
    "*.ngrok-free.app",
    "*.ngrok-free.dev",
    "*.ngrok.app",
    "*.ngrok.dev",
    "*.ngrok.io",
)


def _validate_allowed_hosts(allowed_hosts: list[str] | None) -> list[str]:
    """Validate and normalize allowed Host header entries.

    Args:
        allowed_hosts: Optional list of host names or IP addresses without
            URL schemes or ports.

    Returns:
        list[str]: Cleaned allowed host entries.

    Raises:
        ValueError: If an entry is empty or includes a URL scheme or port.
    """
    if not allowed_hosts:
        return []
    cleaned: list[str] = []
    for entry in allowed_hosts:
        host = entry.strip()
        if not host:
            raise ValueError("allowed_hosts entries cannot be empty")
        has_scheme = "://" in host
        has_port = (
            host.count(":") == 1 and host.rsplit(":", 1)[1].isdigit()
        ) or "]:" in host
        if has_scheme or has_port:
            raise ValueError(
                f"Invalid allowed_hosts entry {entry!r}: pass a host name or "
                "IP address without a URL scheme or port"
            )
        cleaned.append(host)
    return cleaned


class AnnotationLauncher:
    """Launches the annotation interface (FastAPI + React)."""

    def __init__(
        self,
        eval_data: EvalData,
        eval_task: EvalTask,
        annotations_dir: str,
        port: int | None = None,
        host: str | None = None,
        allowed_hosts: list[str] | None = None,
    ):
        """Initialize the launcher.

        Args:
            eval_data: Evaluation data to annotate.
            eval_task: Task configuration.
            annotations_dir: Directory to save annotations.
            port: Optional port number for the server.
            host: Optional network interface for the server to bind to.
                Defaults to "127.0.0.1" (this machine only). Pass "0.0.0.0"
                to accept connections from other machines, for example when
                the server runs inside a Docker container. Ignored when the
                server is exposed through ngrok, which always uses 127.0.0.1.
            allowed_hosts: Optional extra host names that the server accepts in
                the Host header of a request. Pass host names or IP addresses
                without URL schemes or ports. The server always accepts
                "localhost" and "127.0.0.1", and also the ngrok domains when
                ngrok is used. A name can start with "*." to match all
                subdomains. This protects the server against DNS rebinding.
                If the server binds to a host that is not loopback and this is
                not given, the server accepts every host and logs a warning.
        """
        self.eval_task = eval_task
        self.eval_data = eval_data
        self.annotations_dir = annotations_dir
        self.port = port or _DEFAULT_PORT
        self.host = host or _DEFAULT_HOST
        self.allowed_hosts = _validate_allowed_hosts(allowed_hosts)

        os.makedirs(self.annotations_dir, exist_ok=True)

    def _is_port_occupied(self, port: int | None = None) -> bool:
        """Check if port is in use.

        Args:
            port: Port to check. Defaults to self.port.

        Returns:
            bool: True if port is occupied.
        """
        port = port or self.port
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(1)
                result = sock.connect_ex(("localhost", port))
                return result == 0
        except OSError:
            return False

    def _find_available_port(self) -> int:
        """Find next available port starting from self.port + 1.

        Returns:
            int: An available port number.
        """
        port = self.port + 1
        while port < 65535:
            if not self._is_port_occupied(port):
                return port
            port += 1
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("localhost", 0))
            return sock.getsockname()[1]

    def _get_static_dir(self) -> str | None:
        """Find frontend build directory.

        Returns:
            str | None: Path to dist directory if it exists.
        """
        candidate = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "frontend", "dist"
        )
        if os.path.isdir(candidate):
            return candidate
        return None

    def _resolve_allowed_hosts(self, use_ngrok: bool) -> list[str]:
        """Get the host names that the server accepts in the Host header.

        Args:
            use_ngrok: Whether the server is exposed through ngrok.

        Returns:
            list[str]: The allowed host patterns. ["*"] means every host.
        """
        bind_host = _NGROK_HOST if use_ngrok else self.host
        if bind_host not in _LOOPBACK_BIND_HOSTS and not self.allowed_hosts:
            logger.warning(
                f"The annotation server binds to {bind_host} and no allowed_hosts "
                "is given, so it accepts requests for every Host header. DNS "
                "rebinding protection is off. To turn it on, pass the host names "
                "that annotators use to reach the server, for example "
                'allowed_hosts=["annotate.example.com"].'
            )
            return ["*"]

        hosts: list[str] = list(_LOOPBACK_HOST_HEADERS)
        if use_ngrok:
            hosts.extend(_NGROK_HOST_HEADERS)
        hosts.extend(h for h in self.allowed_hosts if h not in hosts)
        return hosts

    def build_app(self, use_ngrok: bool = False) -> FastAPI:
        """Build the annotation app with the Host header check.

        The app refuses a request with HTTP 400 when its Host header is not in
        the allow-list. This stops DNS rebinding attacks from a web page in the
        browser of the user.

        Args:
            use_ngrok: Whether the server is exposed through ngrok.

        Returns:
            FastAPI: The configured application.
        """
        app = create_app(
            eval_task=self.eval_task,
            eval_data=self.eval_data,
            annotations_dir=self.annotations_dir,
            static_dir=self._get_static_dir(),
        )
        app.add_middleware(
            TrustedHostMiddleware,
            allowed_hosts=self._resolve_allowed_hosts(use_ngrok),
            www_redirect=False,
        )
        return app

    def launch(
        self,
        use_ngrok: bool = False,
        traffic_policy_file: str | None = None,
    ) -> None:
        """Launch the annotation interface.

        Args:
            use_ngrok: Whether to expose via ngrok tunnel.
            traffic_policy_file: Optional ngrok traffic policy file path.

        Raises:
            ValueError: If traffic_policy_file given without use_ngrok.
        """
        if traffic_policy_file and not use_ngrok:
            raise ValueError(
                "Traffic policy file provided but ngrok is not being used."
            )

        if self._is_port_occupied():
            original_port = self.port
            self.port = self._find_available_port()
            logger.info(f"Port {original_port} in use, using port {self.port} instead")

        app = self.build_app(use_ngrok=use_ngrok)

        if use_ngrok:
            self._launch_with_ngrok(app, traffic_policy_file)
        else:
            logger.info(f"Starting annotation server on {self.host}:{self.port}")
            uvicorn.run(app, host=self.host, port=self.port)

    def _launch_with_ngrok(self, app, traffic_policy_file: str | None) -> None:  # type: ignore[type-arg]
        """Launch with ngrok tunnel.

        Args:
            app: FastAPI application instance.
            traffic_policy_file: Optional traffic policy file path.
        """
        import threading

        server_thread = threading.Thread(
            target=uvicorn.run,
            kwargs={"app": app, "host": _NGROK_HOST, "port": self.port},
            daemon=True,
        )
        server_thread.start()
        time.sleep(2)

        ngrok_cmd = ["ngrok", "http", str(self.port)]
        if traffic_policy_file:
            ngrok_cmd.extend(["--traffic-policy-file", traffic_policy_file])

        try:
            ngrok_process = subprocess.Popen(ngrok_cmd)
            ngrok_process.wait()
        except KeyboardInterrupt:
            pass
