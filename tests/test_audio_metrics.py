"""Tests for the jiwer-based audio metrics."""

import pytest

import fasteval as fe
from fasteval.metrics.audio import (
    CharacterErrorRateMetric,
    MatchErrorRateMetric,
    WordErrorRateMetric,
)
from fasteval.models.evaluation import EvalInput

pytest.importorskip("jiwer")

METRICS = [WordErrorRateMetric, CharacterErrorRateMetric, MatchErrorRateMetric]


@pytest.mark.asyncio
@pytest.mark.parametrize("metric_class", METRICS)
@pytest.mark.parametrize("normalize_text", [True, False])
async def test_perfect_transcript(metric_class: type, normalize_text: bool) -> None:
    result = await metric_class(normalize_text=normalize_text).evaluate(
        EvalInput(actual_output="the quick fox", expected_output="the quick fox")
    )
    assert result.score == 1.0
    assert result.passed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metric_class, hypothesis, score",
    [
        # Case, punctuation and repeated spaces are normalized.
        (WordErrorRateMetric, "the  quick, brown fox", 1.0),
        (MatchErrorRateMetric, "the  quick, brown fox", 1.0),
        # A removed dash does not leave an empty word behind.
        (WordErrorRateMetric, "the quick - brown fox", 1.0),
        # One of four words is wrong, missing or added.
        (WordErrorRateMetric, "the quik brown fox", 0.75),
        (WordErrorRateMetric, "the quick brown", 0.75),
        (WordErrorRateMetric, "the quick brown red fox", 0.75),
        (MatchErrorRateMetric, "the quick brown red fox", 0.8),
        # CER keeps punctuation: one added character on a 20-character reference.
        (CharacterErrorRateMetric, "the  quick brown fox.", 1.0),
        (CharacterErrorRateMetric, "the quick, brown fox.", 0.95),
        # Nothing but punctuation, and far too many words.
        (WordErrorRateMetric, "...", 0.0),
        (WordErrorRateMetric, "no " * 50, 0.0),
    ],
)
async def test_default_normalization(
    metric_class: type, hypothesis: str, score: float
) -> None:
    result = await metric_class().evaluate(
        EvalInput(actual_output=hypothesis, expected_output="The quick brown fox.")
    )
    assert result.score == pytest.approx(score)


@fe.word_error_rate(threshold=0.95)
@fe.character_error_rate(threshold=0.95)
@fe.match_error_rate(threshold=0.95)
def test_decorators_with_defaults() -> None:
    fe.score(
        actual_output="the quick brown fox",
        expected_output="The quick brown fox",
    )
