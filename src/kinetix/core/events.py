from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

class BaseEvent(BaseModel):
    """Base class shared by all agent events."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    event_type: str

class TokenChunkEvent(BaseEvent):
    """A streamed text or reasoning chunk from the LLM."""

    event_type: Literal["token_chunk"] = "token_chunk"

    text: str

    is_reasoning: bool = False

class ToolCallRequestedEvent(BaseEvent):
    """An LLM-requested tool invocation."""

    event_type: Literal["tool_call_requested"] = "tool_call_requested"

    call_id: str

    tool_name: str

    arguments: dict[str, Any]

class ApprovalRequiredEvent(BaseEvent):
     """A tool operation requiring explicit approval."""

     event_type: Literal["approval_required"] = "approval_required"

     call_id: str

     tool_name: str

     description: str

     diff_preview: str | None = None

class ToolResultEvent(BaseEvent):
    """The result of a tool execution."""

    event_type: Literal["tool_result"] = "tool_result"
    call_id: str
    tool_name: str
    success: bool
    output: str

class TurnMetricsEvent(BaseEvent):
    """Aggregated usage and cost metrics for an agent turn."""

    event_type: Literal["turn_metrics"] = "turn_metrics"
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)

class ErrorEvent(BaseEvent):
    """An error encountered during agent execution."""
    event_type: Literal["error"] = "error"
    message: str
    recoverable: bool = True

KinetixEvent: TypeAlias = (
    TokenChunkEvent
    | ToolCallRequestedEvent
    | ApprovalRequiredEvent
    | ToolResultEvent
    | TurnMetricsEvent
    | ErrorEvent
)

__all__ = [
    "BaseEvent",
    "TokenChunkEvent",
    "ToolCallRequestedEvent",
    "ApprovalRequiredEvent",
    "ToolResultEvent",
    "TurnMetricsEvent",
    "ErrorEvent",
    "KinetixEvent",
]
