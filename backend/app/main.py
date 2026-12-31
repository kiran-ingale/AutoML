import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.app.api.health import router as health_router
from backend.app.api.runs import router as runs_router
from backend.app.core.config import get_settings, load_tfm_environment
from backend.app.core.db import get_db, get_session_factory
from backend.app.worker import recover_local_jobs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

load_tfm_environment()
settings = get_settings()


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    # An application using an alternate database dependency must never start
    # a background consumer against the default database.
    if (
        settings.training_runner != "local"
        or not settings.database_url
        or get_db in application.dependency_overrides
    ):
        yield
        return
    stop = asyncio.Event()
    recovery = asyncio.create_task(recover_local_jobs(get_session_factory(), stop))
    try:
        yield
    finally:
        stop.set()
        await recovery


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.include_router(health_router)
app.include_router(runs_router)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    del request
    errors = [
        {
            "loc": list(error["loc"]),
            "msg": error["msg"],
            "type": error["type"],
        }
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})
