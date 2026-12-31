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
