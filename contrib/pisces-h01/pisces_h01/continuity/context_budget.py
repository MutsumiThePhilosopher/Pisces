"""Report wire bytes and model tokens in their respective units."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ContextBudget:
    max_input_bytes: int
    context_window_tokens: int | None
    reserved_output_tokens: int

    def accepts_wire(self, payload: bytes) -> bool:
        return len(payload) <= self.max_input_bytes

    def diagnostic(self, payload: bytes, *, cold_from_bytes: int | None = None) -> dict:
        available = self.context_window_tokens
        return dict(wire_bytes=len(payload), max_input_bytes=self.max_input_bytes,
                    context_window_tokens=available,
                    reserve_output_tokens=self.reserved_output_tokens,
                    nominal_input_tokens=None if available is None else
                        max(0, available - self.reserved_output_tokens),
                    estimated_input_tokens=None, cold_from_bytes=cold_from_bytes)
