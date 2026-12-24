import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi import Path as PathParam
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from hayhooks.server.utils.base_pipeline_wrapper import BasePipelineWrapper

router = APIRouter()


def _draw_png_bytes(draw_fn: Callable[..., Any]) -> bytes:
    fd, fpath = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    temp_path = Path(fpath)
    try:
        draw_fn(path=temp_path)
        return temp_path.read_bytes()
    finally:
        temp_path.unlink(missing_ok=True)


@router.get(
    "/draw/{pipeline_name}",
    tags=["config"],
    operation_id="pipeline_draw",
    summary="Generate a pipeline diagram",
    description=(
        "Returns a PNG image visualization of the specified pipeline. Returns 404 if the pipeline doesn't exist "
        "or 501 if it does not support drawing."
    ),
    response_class=Response,
    responses={
        200: {"content": {"image/png": {}}, "description": "A PNG visualization of the pipeline graph"},
        404: {"description": "Pipeline not found"},
        501: {"description": "Pipeline does not support drawing"},
    },
)
async def draw(
    request: Request,
    pipeline_name: str = PathParam(description="Name of the pipeline to visualize", examples=["my_pipeline"]),
) -> Response:
    pipeline = request.app.state.pipeline_registry.get(pipeline_name)

    if pipeline is None:
        raise HTTPException(status_code=404, detail=f"Pipeline '{pipeline_name}' not found")

    if isinstance(pipeline, BasePipelineWrapper):
        pipeline = pipeline.pipeline

    draw_fn = getattr(pipeline, "draw", None)
    if not callable(draw_fn):
        raise HTTPException(status_code=501, detail=f"Pipeline '{pipeline_name}' does not support drawing")

    png_bytes = await run_in_threadpool(_draw_png_bytes, draw_fn)
    return Response(content=png_bytes, media_type="image/png")
