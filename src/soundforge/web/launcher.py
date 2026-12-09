"""Loopback server launcher starting Local Web Studio (+ optional embedded local Worker)."""

from __future__ import annotations

import socket
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from soundforge.core.env import load_dotenv_file
from soundforge.core.project import ProjectPaths
from soundforge.core.service import SoundForgeService
from soundforge.web.server import create_web_app
from soundforge.worker.server import create_worker_app

_RUNNING_SERVERS: dict[tuple[str, int], tuple[uvicorn.Server, threading.Thread]] = {}


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        return sock.connect_ex((host, port)) == 0


def start_background_uvicorn(app, *, host: str = "127.0.0.1", port: int) -> str:
    """Start a FastAPI app in a daemon thread if not already listening on (host, port)."""
    key = (host, port)
    if _is_port_open(host, port):
        return f"http://{host}:{port}"

    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    _RUNNING_SERVERS[key] = (server, thread)

    for _ in range(40):
        if _is_port_open(host, port):
            break
        time.sleep(0.1)
    return f"http://{host}:{port}"


def launch_studio(
    project_root: Path,
    *,
    port: int = 8200,
    with_worker: bool = True,
    worker_port: int = 8100,
    open_browser: bool = True,
    blocking: bool = True,
    auto_init: bool = True,
) -> dict[str, object]:
    """Launch Local Web Studio (and optional embedded worker) on 127.0.0.1 loopback."""
    load_dotenv_file()
    resolved = project_root.resolve()
    paths = ProjectPaths.from_root(resolved)
    if not paths.agent_dir.is_dir():
        if auto_init:
            resolved.mkdir(parents=True, exist_ok=True)
            SoundForgeService.init_project(resolved)
        else:
            SoundForgeService.open(resolved)

    worker_url: str | None = None
    if with_worker:
        worker_app = create_worker_app()
        worker_url = start_background_uvicorn(worker_app, host="127.0.0.1", port=worker_port)

    web_app = create_web_app(resolved)
    studio_url = f"http://127.0.0.1:{port}"

    if blocking:
        if open_browser:
            threading.Timer(0.9, lambda: webbrowser.open(studio_url)).start()
        uvicorn.run(web_app, host="127.0.0.1", port=port, log_level="info")
    else:
        start_background_uvicorn(web_app, host="127.0.0.1", port=port)
        if open_browser:
            webbrowser.open(studio_url)

    return {
        "studio_url": studio_url,
        "worker_url": worker_url,
        "project_root": str(resolved),
    }
