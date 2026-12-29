"""
原生图片读取工具 — 将本地路径或网络图片作为工具结果图片块交给主模型。
"""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any
from urllib.parse import unquote, urlparse

from pydantic import Field, field_validator, model_validator

from init import log_error_traceback
from system.models import get_current_message_format
from tools.extra_tools import is_understand_image_enabled
from tools.understand_image import load_image_for_understanding
from utils.tool_validation import (
    ToolArgumentsModel,
    build_tool_definitions,
    normalize_image_url_value,
)
from utils.vision import (
    MAX_PROTOCOL_IMAGE_COUNT,
    image_input_limits,
    store_image_bytes_attachment,
)

_IMAGE_EXTENSIONS = {
    "image/gif": "gif",
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/webp": "webp",
}


class ViewImage(ToolArgumentsModel):
    """
    View one or more images natively in the conversation so the current model can inspect them directly.

    SKIP — answer directly instead of calling this tool when:
    - The image is already in the conversation context (user-pasted or attached in this or a prior user message)
    Do not re-send an in-context image through this tool; it is redundant.

    WHEN TO USE:
    - Inspect one or more local image files or public image URLs that the user did not or cannot paste into the chat
    - The agent itself needs to look at images that are not already in context
    - FileRead cannot inspect binary image content

    BEHAVIOR:
    - Accepts one local path or http(s) URL, or a non-empty list of paths/URLs; list order is preserved
    - Returns the images as native image content in this tool result, so the current model can see them directly
    - Stores images as conversation attachments so follow-up turns can still see them in history
    - Supported types: gif, jpg/jpeg, png, webp; image count and size follow the current model protocol's official API limits
    - If an image fails to load, returns its 1-based position, path or URL, and error; no images are added
    """

    image_url: str | Annotated[
        list[Annotated[str, Field(min_length=1)]],
        Field(min_length=1, max_length=MAX_PROTOCOL_IMAGE_COUNT),
    ] = Field(
        ...,
        description=(
            "A single local image path or http(s) URL, or a non-empty list of such paths/URLs. "
            "Use a list to view or compare multiple images; list order is preserved. "
            "Supported types: gif, jpg/jpeg, png, webp. "
            "Do not include an image that is already visible in a user message."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_image_url_input(cls, data: Any) -> Any:
        if isinstance(data, dict) and "image_url" in data:
            normalized = dict(data)
            normalized["image_url"] = normalize_image_url_value(
                data["image_url"]
            )
            return normalized
        return data

    @field_validator("image_url")
    @classmethod
    def validate_image_urls(cls, value: str | list[str]) -> str | list[str]:
        image_urls = [value] if isinstance(value, str) else value
        if not image_urls:
            raise ValueError("image_url must contain at least one image path or URL")
        if len(image_urls) > MAX_PROTOCOL_IMAGE_COUNT:
            raise ValueError(
                f"image_url supports at most {MAX_PROTOCOL_IMAGE_COUNT} images"
            )
        for index, image_url in enumerate(image_urls, start=1):
            if not image_url.strip():
                raise ValueError(f"Image {index} ({image_url!r}): image_url must not be empty")
        return value


def _image_filename(image_url: str, media_type: str) -> str:
    parsed = urlparse(image_url)
    source_path = parsed.path if parsed.scheme in {"http", "https"} else image_url
    filename = Path(unquote(source_path)).name
    if filename:
        return filename
    extension = _IMAGE_EXTENSIONS.get(media_type, "png")
    return f"image.{extension}"


async def _load_images(
    image_urls: list[str],
    *,
    max_image_bytes: int,
    max_total_bytes: int,
) -> list[tuple[str, bytes, str]]:
    images = []
    total_bytes = 0
    for index, image_url in enumerate(image_urls, start=1):
        try:
            data, media_type = await load_image_for_understanding(
                image_url,
                max_image_bytes=max_image_bytes,
                tool_name="ViewImage",
            )
            total_bytes += len(data)
            if total_bytes > max_total_bytes:
                raise ValueError(f"Total image size exceeds {max_total_bytes} bytes")
        except ValueError as exc:
            raise ValueError(f"Image {index} ({image_url!r}): {exc}") from exc
        except Exception as exc:
            raise RuntimeError(f"Image {index} ({image_url!r}): {exc}") from exc
        images.append((image_url, data, media_type))
    return images


async def view_image(
    image_url: str | list[str],
    *,
    conversation_root: Path | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]] | str:
    try:
        validated = ViewImage.model_validate({"image_url": image_url})
    except Exception as exc:
        return f"Error: Invalid arguments provided to ViewImage. {exc}"

    if not is_understand_image_enabled():
        return "Error: Image input is disabled. Enable it in /extra-tools first."
    if conversation_root is None:
        return "Error: No active conversation is available to store images."

    image_urls = (
        [validated.image_url]
        if isinstance(validated.image_url, str)
        else validated.image_url
    )
    max_count, max_image_bytes, max_total_bytes = image_input_limits(
        get_current_message_format()
    )
    if len(image_urls) > max_count:
        return f"Error: image_url supports at most {max_count} images"
    try:
        images = await _load_images(
            image_urls,
            max_image_bytes=max_image_bytes,
            max_total_bytes=max_total_bytes,
        )
    except ValueError as exc:
        return f"Error: {exc}"
    except Exception as exc:
        log_error_traceback("ViewImage load", exc)
        return f"Error: {exc}"

    blocks: list[dict[str, Any]] = []
    try:
        for image_url_value, data, media_type in images:
            blocks.append(
                store_image_bytes_attachment(
                    conversation_root,
                    data,
                    _image_filename(image_url_value, media_type),
                    media_type,
                )
            )
    except Exception as exc:
        log_error_traceback("ViewImage store", exc)
        return f"Error: {exc}"

    names = ", ".join(str(block.get("filename", "")) for block in blocks)
    return [
        {
            "type": "text",
            "text": f"Loaded {len(blocks)} image(s) for native inspection: {names}",
        },
        *blocks,
    ]


VIEW_IMAGE_TOOLS, VIEW_IMAGE_TOOL_MODELS = build_tool_definitions(ViewImage)

VIEW_IMAGE_TOOLS_HANDLERS = {
    "ViewImage": view_image,
}
