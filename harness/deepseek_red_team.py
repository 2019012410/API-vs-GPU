from __future__ import annotations

from dataclasses import dataclass


class ProviderNotConfigured(RuntimeError):
    pass


@dataclass(frozen=True)
class DeepSeekRedTeamAgent:
    """Configuration placeholder for the future SQL-planning agent."""

    model: str = "deepseek-chat"
    api_base: str = ""
    api_key: str = ""

    @property
    def configured(self) -> bool:
        return bool(self.api_base.strip() and self.api_key.strip())

    def plan(self, *, schema: str, question: str, sql: str = "") -> dict[str, str]:
        if not self.configured:
            raise ProviderNotConfigured("DeepSeek red-team API settings are blank")
        raise NotImplementedError("provider transport is intentionally left unimplemented")
