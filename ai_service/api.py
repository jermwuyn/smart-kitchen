"""API cho NestJS gọi (T35, T33c). Chạy ở thư mục gốc của repo:

    uvicorn ai_service.api:app --port 8000
    mở http://127.0.0.1:8000/docs để thử bằng ảnh thật
"""
import json
import logging
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .pipeline import AiError, AiService

logging.basicConfig(level=logging.INFO)
TOI_DA = 10 * 1024 * 1024


@asynccontextmanager
async def vong_doi(app):
    app.state.ai = AiService()
    yield


app = FastAPI(title="Smart Kitchen AI", lifespan=vong_doi)


class Thieu(BaseModel):
    canonicalIngredientId: str
    requiredQuantity: Optional[float] = None
    unit: Optional[str] = None


class TrongKho(BaseModel):
    canonicalIngredientId: str
    quantity: float = Field(ge=0)
    unit: Optional[str] = None


class YeuCauThayThe(BaseModel):
    recipeId: Optional[str] = None
    recipeTitle: Optional[str] = None
    ingredientIds: list[str] = []
    missing: list[Thieu] = Field(min_length=1, max_length=10)
    inventory: list[TrongKho]


def _loi(ma, thong_bao, http):
    return JSONResponse({"success": False, "error": {"code": ma, "message": thong_bao}}, http)


@app.exception_handler(AiError)
def loi_ai(_: Request, e: AiError):
    return _loi(e.ma, e.thong_bao, e.http)


@app.exception_handler(RequestValidationError)
def loi_dau_vao(_: Request, e: RequestValidationError):
    return _loi("INVALID_REQUEST", "; ".join(".".join(map(str, x["loc"])) + ": " + x["msg"] for x in e.errors()), 400)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "backends": request.app.state.ai.health()}


@app.post("/api/v1/ai/scan-inventory")
def scan_inventory(request: Request, image: UploadFile = File(...),
                   mode: Literal["RECEIPT", "INGREDIENTS"] = Form(...),
                   inventory: str = Form("[]", description="JSON: [{id, canonicalIngredientId, quantity, unit}]"),
                   remainingQuota: Optional[int] = Form(None)):
    du_lieu = image.file.read(TOI_DA + 1)
    if len(du_lieu) > TOI_DA:
        raise AiError("IMAGE_TOO_LARGE", "Ảnh lớn hơn 10 MB.", 413)
    try:
        kho = json.loads(inventory)
        assert isinstance(kho, list) and all(isinstance(x, dict) for x in kho)
    except (ValueError, AssertionError):
        raise AiError("INVALID_REQUEST", "inventory phải là danh sách JSON.", 400) from None
    return request.app.state.ai.scan(du_lieu, mode, kho, remainingQuota)


@app.post("/api/v1/ai/substitute")
def substitute(request: Request, yeu_cau: YeuCauThayThe):
    return request.app.state.ai.substitute(yeu_cau.model_dump())
