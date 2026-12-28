"""Langfuse SDK wrapper for fasteval integration."""

from contextlib import contextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Union

from fasteval_langfuse.config import get_config

if TYPE_CHECKING:
    from langfuse import Langfuse


class LangfuseClient:
    """
    Wrapper around Langfuse SDK for trace fetching and score reporting.

    Handles authentication, API calls, and error handling.
    """

    def __init__(
        self,
        public_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        host: Optional[str] = None,
    ):
        """
        Initialize Langfuse client.

        Args:
            public_key: Override config public key
            secret_key: Override config secret key
            host: Override config host

        Raises:
            ValueError: If credentials are missing
        """
        config = get_config()

        self.public_key = public_key or config.public_key
        self.secret_key = secret_key or config.secret_key
        self.host = host or config.host

        if not self.public_key or not self.secret_key:
            raise ValueError(
                "Langfuse credentials required. Set via config or environment variables "
                "(LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY)"
            )

        # Lazy import to avoid dependency issues in tests
        try:
            from langfuse import Langfuse
        except ImportError as e:
            raise ImportError(
                "Langfuse SDK not installed. Install with: pip install 'langfuse>=4.0.0'"
            ) from e

        self._client = Langfuse(
            public_key=self.public_key,
            secret_key=self.secret_key,
            base_url=self.host,
        )

    def fetch_traces(
        self,
        project: Optional[str] = None,
        tags: Optional[List[str]] = None,
        from_timestamp: Optional[str] = None,
        to_timestamp: Optional[str] = None,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fetch traces from Langfuse.

        Args:
            project: Project name to filter by
            tags: List of tags to filter by
            from_timestamp: Start timestamp (ISO 8601)
            to_timestamp: End timestamp (ISO 8601)
            user_id: Filter by user ID
            session_id: Filter by session ID
            limit: Maximum number of traces to fetch

        Returns:
            List of trace dictionaries
        """
        # The v4 API is paginated; collect pages until ``limit`` is reached.
        traces: List[Dict[str, Any]] = []
        page = 1
        while limit is None or len(traces) < limit:
            page_size = 100 if limit is None else min(100, limit - len(traces))
            response = self._client.api.trace.list(
                page=page,
                limit=page_size,
                name=project,
                tags=tags or None,
                user_id=user_id,
                session_id=session_id,
                from_timestamp=_to_datetime(from_timestamp),
                to_timestamp=_to_datetime(to_timestamp),
            )
            traces.extend(self._trace_to_dict(t) for t in response.data)
            total_pages = getattr(response.meta, "total_pages", page)
            if not response.data or page >= total_pages:
                break
            page += 1
        return traces if limit is None else traces[:limit]

    def push_score(
        self,
        trace_id: str,
        name: str,
        value: float,
        comment: Optional[str] = None,
    ) -> None:
        """
        Push an evaluation score to a Langfuse trace.

        Args:
            trace_id: Langfuse trace ID
            name: Score name
            value: Score value (0.0-1.0)
            comment: Optional score comment/reasoning
        """
        self._client.create_score(
            trace_id=trace_id,
            name=name,
            value=value,
            comment=comment,
        )

    def fetch_dataset_raw(
        self,
        name: str,
        version: Optional[Union[str, datetime]] = None,
    ) -> List[Any]:
        """
        Return native Langfuse ``DatasetItem`` objects.

        Pass them to :meth:`run_dataset_item` to create linked traces in
        Langfuse Experiments.

        Args:
            name: Dataset name
            version: Optional dataset version (a timestamp: ``datetime`` or
                ISO 8601 string); returns the dataset as of that time

        Returns:
            List of DatasetItem objects
        """
        dataset = self._client.get_dataset(name, version=_to_datetime(version))
        return list(dataset.items)

    @contextmanager
    def run_dataset_item(
        self,
        item: Any,
        run_name: str,
        description: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Any]:
        """
        Trace one dataset item as part of an experiment run.

        v4 dataset items have no ``run()`` method, so this does what it did:
        opens a root span and links its trace to the item under ``run_name``.
        Yields the root span (use ``span.score_trace(...)`` to attach scores).
        """
        with self._client.start_as_current_observation(
            name="experiment-item-run"
        ) as span:
            with span.start_as_current_observation(
                name="experiment-item-task",
                as_type="span",
                input=getattr(item, "input", None),
                metadata=getattr(item, "metadata", None),
            ) as task_span:
                self._client.api.dataset_run_items.create(
                    run_name=run_name,
                    run_description=description,
                    metadata=metadata,
                    dataset_item_id=item.id,
                    trace_id=span.trace_id,
                    observation_id=task_span.id,
                )
                yield span

    def fetch_dataset(
        self,
        name: str,
        version: Optional[Union[str, datetime]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fetch dataset items from Langfuse as dictionaries.

        Args:
            name: Dataset name
            version: Optional dataset version

        Returns:
            List of dataset item dictionaries
        """
        items = self.fetch_dataset_raw(name=name, version=version)
        return [self._dataset_item_to_dict(item) for item in items]

    def _trace_to_dict(self, trace: Any) -> Dict[str, Any]:
        """Convert Langfuse trace object to dictionary."""
        return {
            "id": trace.id,
            "timestamp": trace.timestamp,
            "name": trace.name,
            "user_id": getattr(trace, "user_id", None),
            "session_id": getattr(trace, "session_id", None),
            "tags": getattr(trace, "tags", []),
            "metadata": getattr(trace, "metadata", {}),
            "input": getattr(trace, "input", None),
            "output": getattr(trace, "output", None),
            "scores": getattr(trace, "scores", []),
        }

    def _dataset_item_to_dict(self, item: Any) -> Dict[str, Any]:
        """Convert Langfuse dataset item to dictionary."""
        return {
            "id": item.id,
            "input": item.input,
            "expected_output": item.expected_output,
            "metadata": getattr(item, "metadata", {}),
        }

    def flush(self) -> None:
        """Flush pending scores to Langfuse."""
        self._client.flush()


def _to_datetime(value: Optional[Union[str, datetime]]) -> Optional[datetime]:
    """Coerce an ISO 8601 string (``Z`` suffix allowed) to a datetime."""
    if value is None or isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value.replace("Z", "+00:00"))
