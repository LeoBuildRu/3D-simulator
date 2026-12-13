"""Read-only HTTP adapter for the operation3D API."""

import mimetypes
import re
from urllib.parse import quote

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask


UUID = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
FULL_ID = rf"{UUID}(?:_airy_[0-9a-f]{{8}})?_[0-9]{{14}}"
RESULT = re.compile(rf"({FULL_ID})_result\.obj")


def check_status(status: int, endpoint: str, missing: str) -> None:
    if status in (404, 410):
        raise HTTPException(404, missing)
    if not 200 <= status < 300:
        raise HTTPException(502, f"OP3D API {endpoint} вернул HTTP {status}.")


def asset_path(path: str) -> str:
    if "\\" in path or "\x00" in path or any(part in ("", ".", "..") for part in path.split("/")):
        raise HTTPException(400, "Недопустимый путь к файлу.")
    return quote(path, safe="/")


def production_routes(client: httpx.AsyncClient) -> APIRouter:
    router = APIRouter()

    async def read_json(endpoint: str, *, payload=None, params=None, missing="Данные отсутствуют.") -> dict:
        try:
            response = await (
                client.post(endpoint, json=payload) if payload is not None
                else client.get(endpoint, params=params)
            )
        except httpx.RequestError as error:
            raise HTTPException(502, f"Не удалось связаться с OP3D API {endpoint}.") from error
        check_status(response.status_code, endpoint, missing)
        try:
            data = response.json()
        except ValueError as error:
            raise HTTPException(502, f"OP3D API {endpoint} вернул неверный JSON.") from error
        if not isinstance(data, dict):
            raise HTTPException(502, f"OP3D API {endpoint} вернул неверную структуру данных.")
        return data

    async def stream(endpoint: str, filename: str, *, params=None) -> StreamingResponse:
        for attempt in range(2):
            request = client.build_request("GET", endpoint, params=params)
            try:
                response = await client.send(request, stream=True)
                break
            except httpx.RequestError as error:
                if attempt:
                    raise HTTPException(502, f"Не удалось получить файл через OP3D API {endpoint}.") from error
        if not response.is_success:
            await response.aclose()
            check_status(response.status_code, endpoint, "Файл отсутствует.")
        headers = {
            name: response.headers[name]
            for name in ("content-length", "content-encoding")
            if name in response.headers
        }
        media_type = response.headers.get("content-type", "application/octet-stream")
        if media_type == "application/octet-stream":
            media_type = mimetypes.guess_type(filename)[0] or media_type
        return StreamingResponse(
            response.aiter_raw(), media_type=media_type, headers=headers,
            background=BackgroundTask(response.aclose),
        )

    @router.get("/viewer/record/{record_id}")
    async def record(record_id: str) -> dict:
        record_id = record_id.lower()
        full_id = re.fullmatch(FULL_ID, record_id)
        if not full_id and not re.fullmatch(UUID, record_id):
            raise HTTPException(400, "Укажите UUID или полный идентификатор записи.")
        if full_id:
            meta = await read_json("/download", params={"file": f"{record_id}.json"}, missing="Запись не найдена.")
        else:
            meta = await read_json(
                "/get_measurement_meta", payload={"legacyMeasurementId": record_id}, missing="Запись не найдена.",
            )
        name = meta.get("result_obj")
        result = RESULT.fullmatch(name) if isinstance(name, str) else None
        if not result or (result[1] if full_id else result[1][:36]) != record_id:
            raise HTTPException(404, "У записи нет готового меша наполнителя result.obj.")
        return {"id": result[1], "raw": meta}

    async def config(endpoint: str) -> dict:
        data = await read_json(endpoint, payload={})
        value = data.get("config", data)
        if data.get("status") == "error" or not isinstance(value, dict):
            raise HTTPException(502, f"OP3D API {endpoint} не отдал конфигурацию.")
        return value

    @router.get("/models")
    async def models() -> dict:
        return await config("/get_models_config")

    @router.get("/textures")
    async def textures() -> dict:
        return await config("/get_textures_config")

    @router.get("/result/{filename}")
    async def result_file(filename: str) -> StreamingResponse:
        if not RESULT.fullmatch(filename):
            raise HTTPException(400, "Недопустимое имя файла result.obj.")
        return await stream("/download", filename, params={"file": filename})

    @router.get("/download/texture")
    async def standard_map(path: str) -> StreamingResponse:
        asset_path(path)
        if not path.startswith("textures/"):
            raise HTTPException(400, "Недопустимый путь к стандартной текстуре.")
        return await stream("/download_texture_by_path", path, params={"path": path})

    @router.get("/model_files/{path:path}")
    async def truck_file(path: str) -> StreamingResponse:
        return await stream(f"/model_files/{asset_path(path)}", path)

    @router.get("/record-texture/{record_id}")
    async def photo_manifest(record_id: str) -> dict:
        if not re.fullmatch(FULL_ID, record_id):
            raise HTTPException(400, "Недопустимый идентификатор записи.")
        endpoint = f"/record-texture/{record_id}"
        manifest = await read_json(endpoint, missing="Фототекстура ещё не опубликована.")
        manifest["base_url"] = f"/api{endpoint}/files/"
        return manifest

    @router.get("/record-texture/{record_id}/files/{filename}")
    async def photo_map(record_id: str, filename: str) -> StreamingResponse:
        if not re.fullmatch(FULL_ID, record_id):
            raise HTTPException(400, "Недопустимый идентификатор записи.")
        return await stream(f"/record-texture/{record_id}/files/{asset_path(filename)}", filename)

    return router
