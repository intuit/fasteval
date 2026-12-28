"""Tests for fasteval_langfuse.client."""

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from fasteval_langfuse.client import LangfuseClient


def _make_mock_client():
    """Create a LangfuseClient with mocked internals."""
    client = LangfuseClient.__new__(LangfuseClient)
    client.public_key = "pk-test"
    client.secret_key = "sk-test"
    client.host = "https://cloud.langfuse.com"
    client._client = MagicMock()
    return client


class TestLangfuseClientInit:
    def test_missing_credentials(self):
        with (
            patch.dict(
                "os.environ",
                {"LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": ""},
                clear=False,
            ),
            patch(
                "fasteval_langfuse.config.get_config",
                return_value=MagicMock(public_key=None, secret_key=None, host="h"),
            ),
        ):
            with pytest.raises(ValueError, match="Langfuse credentials required"):
                LangfuseClient()


class TestFetchTraces:
    def test_fetch_traces_basic(self):
        client = _make_mock_client()
        mock_trace = MagicMock()
        mock_trace.id = "t-1"
        mock_trace.timestamp = "2026-01-01"
        mock_trace.name = "query"
        mock_trace.user_id = "u1"
        mock_trace.session_id = "s1"
        mock_trace.tags = ["prod"]
        mock_trace.metadata = {"key": "val"}
        mock_trace.input = "hello"
        mock_trace.output = "world"
        mock_trace.scores = []

        client._client.api.trace.list.return_value = MagicMock(
            data=[mock_trace], meta=MagicMock(total_pages=1)
        )

        result = client.fetch_traces(project="test")
        assert len(result) == 1
        assert result[0]["id"] == "t-1"
        assert result[0]["input"] == "hello"
        assert result[0]["output"] == "world"

    def test_fetch_traces_with_filters(self):
        client = _make_mock_client()
        client._client.api.trace.list.return_value = MagicMock(
            data=[], meta=MagicMock(total_pages=1)
        )

        client.fetch_traces(
            project="prod",
            tags=["support"],
            user_id="u1",
            session_id="s1",
            from_timestamp="2026-01-01",
            to_timestamp="2026-01-02",
            limit=10,
        )

        call_kwargs = client._client.api.trace.list.call_args[1]
        assert call_kwargs["name"] == "prod"
        assert call_kwargs["tags"] == ["support"]
        assert call_kwargs["user_id"] == "u1"
        assert call_kwargs["session_id"] == "s1"
        assert call_kwargs["limit"] == 10
        assert call_kwargs["from_timestamp"] == datetime(2026, 1, 1)
        assert call_kwargs["to_timestamp"] == datetime(2026, 1, 2)

    def test_fetch_traces_paginates_up_to_limit(self):
        client = _make_mock_client()

        def trace(i):
            t = MagicMock()
            t.id = f"t-{i}"
            return t

        pages = [
            MagicMock(data=[trace(0), trace(1)], meta=MagicMock(total_pages=3)),
            MagicMock(data=[trace(2), trace(3)], meta=MagicMock(total_pages=3)),
            MagicMock(data=[trace(4), trace(5)], meta=MagicMock(total_pages=3)),
        ]
        client._client.api.trace.list.side_effect = pages

        assert len(client.fetch_traces()) == 6
        client._client.api.trace.list.side_effect = pages[:2]
        assert len(client.fetch_traces(limit=3)) == 3



class TestPushScore:
    def test_push_score(self):
        client = _make_mock_client()
        client.push_score(trace_id="t-1", name="correctness", value=0.9, comment="Good")
        client._client.create_score.assert_called_once_with(
            trace_id="t-1", name="correctness", value=0.9, comment="Good"
        )


class TestFetchDataset:
    def test_fetch_dataset(self):
        client = _make_mock_client()
        mock_item = MagicMock()
        mock_item.id = "item-1"
        mock_item.input = "question"
        mock_item.expected_output = "answer"
        mock_item.metadata = {}
        mock_item.version = "v1"

        mock_dataset = MagicMock()
        mock_dataset.items = [mock_item]
        client._client.get_dataset.return_value = mock_dataset

        result = client.fetch_dataset(name="test-ds")
        assert len(result) == 1
        assert result[0]["id"] == "item-1"
        assert result[0]["input"] == "question"
        assert result[0]["expected_output"] == "answer"


class TestFlush:
    def test_flush(self):
        client = _make_mock_client()
        client.flush()
        client._client.flush.assert_called_once()
