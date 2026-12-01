"""
agents/base.py
==============
Minimal multi-agent substrate: a shared **Blackboard** and a **MessageBus**.

The design follows the classic blackboard architecture: specialist agents do
not call each other directly.  Instead each one reads the shared state it needs,
contributes its own result back, and emits a message onto the bus.  The
RiskOrchestrator sequences them and fuses their outputs.  This keeps every agent
independently testable and makes the information flow auditable (the message log
is dumped to `outputs/agent_messages.log`).
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Message:
    sender: str
    kind: str            # INFO | SIGNAL | ALERT
    payload: str
    ts: float = field(default_factory=time.time)

    def __str__(self):
        clock = time.strftime("%H:%M:%S", time.localtime(self.ts))
        return f"[{clock}] {self.sender:<18} {self.kind:<6} | {self.payload}"


class MessageBus:
    """Append-only, observable message log shared by all agents."""

    def __init__(self):
        self._log: List[Message] = []

    def post(self, sender, kind, payload):
        msg = Message(sender, kind, payload)
        self._log.append(msg)
        return msg

    def history(self, kind=None):
        return [m for m in self._log if kind is None or m.kind == kind]

    def dump(self, path):
        with open(path, "w") as f:
            f.write("\n".join(str(m) for m in self._log))


class Blackboard(dict):
    """A plain dict with attribute-style access for shared agent state."""

    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


class Agent:
    """Base class: every agent has a name, the bus, and a `run(bb)` method."""

    name = "agent"

    def __init__(self, bus: MessageBus):
        self.bus = bus

    def say(self, payload, kind="INFO"):
        return self.bus.post(self.name, kind, payload)

    def run(self, bb: Blackboard) -> Blackboard:        # pragma: no cover
        raise NotImplementedError
