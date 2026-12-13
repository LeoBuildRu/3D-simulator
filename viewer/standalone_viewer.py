"""Loopback HTTP server and Windows app-window launcher for the OP3D viewer."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from queue import Empty, Queue
from urllib.parse import urlencode

import httpx
import uvicorn
from fastapi import FastAPI, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from production_api import FULL_ID, UUID, production_routes


ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "web"
DIST = FRONTEND / "dist"
DECODER = FRONTEND / "node_modules/three/examples/jsm/libs/draco/gltf"


def upstream_url() -> httpx.URL:
    path = ROOT / "upstream.url"
    value = os.getenv("OP3D_VIEWER_UPSTREAM")
    if not value and path.is_file():
        value = path.read_text(encoding="utf-8-sig").strip()
    if not value:
        raise RuntimeError("Укажите URL API в OP3D_VIEWER_UPSTREAM или файле upstream.url.")
    try:
        url = httpx.URL(value)
    except httpx.InvalidURL as error:
        raise RuntimeError("Неверный URL API.") from error
    if url.scheme not in ("http", "https") or not url.host or url.query or url.fragment:
        raise RuntimeError("Укажите базовый URL API с http:// или https://.")
    return url


class ViewerStatus(BaseModel):
    ok: bool
    message: str


def create_app(statuses: Queue[ViewerStatus], url: httpx.URL) -> FastAPI:
    client = httpx.AsyncClient(
        base_url=url, timeout=60, headers={"Accept-Encoding": "identity"},
        limits=httpx.Limits(keepalive_expiry=5.0),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with client:
            yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(production_routes(client), prefix="/api")

    @app.post("/viewer-status")
    async def viewer_status(status: ViewerStatus) -> Response:
        statuses.put(status)
        return Response(status_code=204)

    app.mount("/draco", StaticFiles(directory=DECODER))
    app.mount("/", StaticFiles(directory=DIST, html=True))
    return app


def find_browser() -> Path:
    for folder in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        root = os.getenv(folder)
        if root:
            for name in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
                browser = Path(root) / name
                if browser.is_file():
                    return browser
    for name in ("chrome.exe", "msedge.exe"):
        if path := shutil.which(name):
            return Path(path)
    raise RuntimeError("Для окна OP3D Viewer нужен Chrome или Microsoft Edge.")


def serve_viewer(record: str, mode: str) -> int:
    browser = find_browser()
    if not (DIST / "index.html").is_file():
        raise RuntimeError("Соберите viewer через setup.cmd.")
    statuses: Queue[ViewerStatus] = Queue()
    config = uvicorn.Config(create_app(statuses, upstream_url()), host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    with config.bind_socket() as listener:
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/?{urlencode({'record': record, 'mode': mode})}"
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                if not thread.is_alive():
                    raise RuntimeError("Локальный сервер просмотра завершился при запуске.")
                time.sleep(0.1)
            else:
                raise RuntimeError("Локальный сервер просмотра не запустился.")

            print(f"Загружаю запись {record} [{mode}] через API…", flush=True)
            with tempfile.TemporaryDirectory(prefix="op3d-viewer-", ignore_cleanup_errors=True) as profile:
                process = subprocess.Popen(
                    [str(browser), f"--user-data-dir={profile}", "--no-first-run",
                     "--no-default-browser-check", "--disable-background-networking",
                     "--disable-background-mode", "--start-maximized", f"--app={url}"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                try:
                    while process.poll() is None:
                        try:
                            status = statuses.get(timeout=0.25)
                        except Empty:
                            continue
                        print(status.message, flush=True)
                        if not status.ok:
                            return 1
                    return process.returncode
                finally:
                    if process.poll() is None:
                        process.terminate()
                        process.wait(timeout=10)
        finally:
            server.should_exit = True
            thread.join(timeout=10)


def main() -> int:
    parser = argparse.ArgumentParser(prog="viewer.cmd", description="Просмотр самосвала и груза по UUID.")
    parser.add_argument("uuid", help="UUID или полный идентификатор с датой")
    parser.add_argument("mode", choices=("standard", "photo"), help="standard — фиксированная текстура, photo — снимок сверху")
    args = parser.parse_args()
    record = args.uuid.lower()
    if not re.fullmatch(rf"{FULL_ID}|{UUID}", record):
        parser.error("Неверный UUID записи.")
    try:
        return serve_viewer(record, args.mode)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Ошибка запуска OP3D Viewer. {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
