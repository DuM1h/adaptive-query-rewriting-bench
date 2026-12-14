from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class QuerySample:
    query_id: str
    query: str
    dialogue_history: list[dict[str, str]] = field(default_factory=list)
    gold_doc_ids: list[str] = field(default_factory=list)


@dataclass
class RewriteResult:
    original_query: str
    rewritten_queries: list[str]
    strategy_name: str
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class BaseQueryRewriter(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        """Унікальний ідентифікатор стратегії."""

    @abstractmethod
    def rewrite(self, sample: QuerySample) -> RewriteResult:
        """Переписує запит на основі наданого зразка запиту.

        Args:
            sample (QuerySample): Зразок запиту для переписування.

        Returns:
            RewriteResult: Результат переписування запиту.
        """