"""
PixelForge API — FastAPI application entry point.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.core.config import settings
from app.database.init_db import init_database
from app.api.routes import router as api_router


# ── Lifespan ─────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle hook."""
    # Startup: create database tables
    init_database()
    yield
    # Shutdown: nothing to clean up yet


# ── Application ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="PixelForge API",
    version=settings.VERSION,
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
app.include_router(api_router)


@app.get("/", include_in_schema=False)
async def root():
    """Redirect the bare root to the interactive API docs."""
    return RedirectResponse(url="/docs")
