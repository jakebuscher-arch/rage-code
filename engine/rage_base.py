"""The few small classes the working loop needs from its surroundings."""
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

BaseEnvironment = Any  # anything with: async exec(command, timeout_sec) -> return_code, stdout, stderr


class AgentCapabilities(SimpleNamespace):
    pass


class AgentContext:
    """What a run used. The loop fills it in."""

    def __init__(self):
        self.n_input_tokens = self.n_cache_tokens = self.n_output_tokens = self.cost_usd = self.metadata = None


class BaseAgent:
    def __init__(self, logs_dir, model_name=None, logger=None, mcp_servers=None, skills_dir=None, **_):
        self.logs_dir, self.model_name, self.mcp_servers, self.skills_dir = Path(logs_dir), model_name, mcp_servers or [], skills_dir
        self.logger = logger or logging.getLogger("rage")
