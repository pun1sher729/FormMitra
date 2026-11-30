"""Form-filling agent package. Owned by stream 01.

`handle_turn` runs one turn through the tool-calling form agent. The engine
dispatches to it when `FORM_AGENT_ENABLED` is set and LLM credentials exist.
"""

from __future__ import annotations

from .controller import handle_turn

__all__ = ["handle_turn"]
