from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


class ToolRegistryError(RuntimeError):
    """Base error for registry validation and execution failures."""


class UnknownToolError(ToolRegistryError):
    pass


class ToolExecutionError(ToolRegistryError):
    pass


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    handler: Callable[..., Any]
    input_schema: dict[str, Any] = field(default_factory=dict)
    validator: Callable[[dict[str, Any]], None] | None = None
    tags: tuple[str, ...] = ()

    def prompt_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "tags": list(self.tags),
        }


class ToolRegistry:
    """Small standalone registry shared by deterministic and LLM execution."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(
        self,
        name: str,
        handler: Callable[..., Any],
        *,
        description: str,
        input_schema: dict[str, Any] | None = None,
        validator: Callable[[dict[str, Any]], None] | None = None,
        tags: tuple[str, ...] = (),
    ) -> ToolDefinition:
        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")
        definition = ToolDefinition(
            name=name,
            description=description,
            handler=handler,
            input_schema=input_schema or {},
            validator=validator,
            tags=tags,
        )
        self._tools[name] = definition
        return definition

    def get(self, name: str) -> ToolDefinition:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise UnknownToolError(f"Unknown tool: {name}") from exc

    def invoke(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        definition = self.get(name)
        payload = dict(arguments or {})
        if definition.validator is not None:
            definition.validator(payload)
        try:
            return definition.handler(**payload)
        except ToolRegistryError:
            raise
        except Exception as exc:
            raise ToolExecutionError(f"Tool {name!r} failed: {exc}") from exc

    def prompt_tools(self) -> list[dict[str, Any]]:
        return [self._tools[name].prompt_dict() for name in sorted(self._tools)]

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))


__all__ = [
    "ToolDefinition",
    "ToolExecutionError",
    "ToolRegistry",
    "ToolRegistryError",
    "UnknownToolError",
]
