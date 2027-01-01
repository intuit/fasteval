"""Tests for image generation metrics."""

import io
from typing import Any

import pytest

from fasteval.metrics.multimodal import CLIPScoreMetric
from fasteval.models.evaluation import EvalInput
from fasteval.models.multimodal import GeneratedImage, ImageInput

Image = pytest.importorskip("PIL.Image")


class RecordingJudge:
    """Judge stub that keeps the messages it was sent."""

    async def invoke(self, messages: list[dict[str, Any]]) -> str:
        self.messages = messages
        return '{"score": 1.0, "reasoning": "ok"}'


def _png() -> ImageInput:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buffer, "PNG")
    return ImageInput(source=buffer.getvalue(), format="bytes")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "image_field",
    [
        {"generated_image": _png()},
        {"generated_image": GeneratedImage(image=_png(), prompt="a red car")},
        {"image": _png()},
    ],
    ids=["generated_image", "GeneratedImage", "image"],
)
async def test_clip_score_sends_the_image_to_the_judge(
    image_field: dict[str, Any],
) -> None:
    judge = RecordingJudge()

    await CLIPScoreMetric(llm_client=judge).evaluate(
        EvalInput(input="a red car", **image_field)
    )

    parts = judge.messages[0]["content"]
    assert [part["type"] for part in parts] == ["image_url", "text"]
