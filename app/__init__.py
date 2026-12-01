"""Aplicação web FastAPI para classificar imagens de frutas/vegetais (saudável x podre).

Uso:
    uvicorn app:app --reload

Rotas:
    GET  /         -> página com formulário para enviar uma imagem
    POST /predict  -> recebe uma imagem (campo `file`) e mostra o resultado em HTML
    GET  /health   -> status da aplicação e do modelo carregado
"""

from __future__ import annotations

import base64
import io
from contextlib import asynccontextmanager
from pathlib import Path

import keras
import numpy as np
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError

from src import config

MODEL_PATH = config.PROJECT_ROOT / "models" / "final" / "melhor_modelo.keras"

# Ordem idêntica à usada no treino (`sorted(set(labels))` em src/data_loader.py).
CLASS_NAMES = [
    "Maçã Saudável (Apple Healthy)", "Maçã Podre (Apple Rotten)",
    "Banana Saudável (Banana Healthy)", "Banana Podre (Banana Rotten)",
    "Pimentão Saudável (Bellpepper Healthy)", "Pimentão Podre (Bellpepper Rotten)",
    "Cenoura Saudável (Carrot Healthy)", "Cenoura Podre (Carrot Rotten)",
    "Pepino Saudável (Cucumber Healthy)", "Pepino Podre (Cucumber Rotten)",
    "Uva Saudável (Grape Healthy)", "Uva Podre (Grape Rotten)",
    "Goiaba Saudável (Guava Healthy)", "Goiaba Podre (Guava Rotten)",
    "Jujuba Saudável (Jujube Healthy)", "Jujuba Podre (Jujube Rotten)",
    "Manga Saudável (Mango Healthy)", "Manga Podre (Mango Rotten)",
    "Laranja Saudável (Orange Healthy)", "Laranja Podre (Orange Rotten)",
    "Romã Saudável (Pomegranate Healthy)", "Romã Podre (Pomegranate Rotten)",
    "Batata Saudável (Potato Healthy)", "Batata Podre (Potato Rotten)",
    "Morango Saudável (Strawberry Healthy)", "Morango Podre (Strawberry Rotten)",
    "Tomate Saudável (Tomato Healthy)", "Tomate Podre (Tomato Rotten)",
]

TOP_K = 3
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/bmp", "image/webp", "image/gif"}

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

state: dict = {}


def load_model(path: Path = MODEL_PATH) -> keras.Model:
    if not path.exists():
        raise FileNotFoundError(f"Modelo não encontrado em {path}")
    return keras.models.load_model(path, compile=False)


def preprocess_image(content: bytes) -> np.ndarray:
    """Converte os bytes da imagem no tensor (1, 224, 224, 3) float32 em [0, 1].

    Replica o pré-processamento do treino: RGB, redimensionamento para
    `config.IMG_SIZE` e normalização `pixels / 255` (normalização "0_1").
    Levanta `ValueError` se o conteúdo não for uma imagem válida.
    """
    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Arquivo não é uma imagem válida.") from exc
    image = image.resize(config.IMG_SIZE, Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state["model"] = load_model()
    yield
    state.clear()


app = FastAPI(
    title="Classificador de frutas e vegetais",
    description="Classifica uma imagem como saudável ou podre, com a classe da fruta/vegetal.",
    lifespan=lifespan,
)
templates = Jinja2Templates(directory=TEMPLATES_DIR)


def render_index(request: Request, status_code: int = 200, **context) -> HTMLResponse:
    context.setdefault("error", None)
    context.setdefault("result", None)
    return templates.TemplateResponse(request, "index.html", context, status_code=status_code)


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return render_index(request)


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...)) -> HTMLResponse:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        return render_index(
            request, 415, error=f"Tipo de arquivo não suportado: {file.content_type}"
        )
    content = await file.read()
    if not content:
        return render_index(request, 400, error="Arquivo vazio.")

    try:
        batch = preprocess_image(content)
    except ValueError as exc:
        return render_index(request, 400, error=str(exc))
    probs = state["model"].predict(batch, verbose=0)[0]

    top_indices = np.argsort(probs)[::-1][:TOP_K]
    top = [
        {"classe": CLASS_NAMES[i], "probabilidade": float(probs[i])}
        for i in top_indices
    ]
    preview = f"data:{file.content_type};base64,{base64.b64encode(content).decode()}"
    return render_index(request, result={"top": top, "preview": preview})


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in state}
