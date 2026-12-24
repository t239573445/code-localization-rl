"""Stateful localization trajectories running in verl's multi-turn vLLM rollout."""
from __future__ import annotations

import asyncio
import contextvars
import json
import os
from functools import lru_cache
from pathlib import Path

from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop
from verl.tools.schemas import ToolResponse

from .common import ROOT
from .environment import LocalizationEnv, TaskStore, multilevel_scores

_ENV = contextvars.ContextVar("localization_environment")
TOOL_NAMES = {"list_files", "search", "list_symbols", "read_function", "read_lines", "submit"}


@lru_cache(maxsize=1)
def task_store():
    return TaskStore([ROOT / "data/tasks/train.jsonl",
                      ROOT / "data/tasks/validation.jsonl"])


class LocalizationAgentLoop(ToolAgentLoop):
    async def run(self, sampling_params, priority=0, **kwargs):
        store = task_store()
        task_id = kwargs["task_id"]
        run_dir = Path(os.environ.get("LOCALIZATION_RUN_DIR", ROOT / "runs/localization"))
        env = LocalizationEnv(store, max_calls=6, max_chars=2000,
                           trace_path=run_dir / f"trajectories-{os.getpid()}.jsonl",
                           trace_context={"framework": "verl", "uid": kwargs.get("uid"),
                                          "step": int(kwargs.get("global_steps", 0)),
                                          "session_id": kwargs.get("session_id"),
                                          "phase": store.tasks[task_id]["split"]})
        await asyncio.to_thread(env.reset, task_id)
        token = _ENV.set(env)
        try:
            output = await super().run(sampling_params, priority=priority, **kwargs)
            output.reward_score = env.get_reward()
            scores = multilevel_scores(env._locations if env._closed else [], env._task["file_changes"])
            output.extra_fields["reward_extra_info"] = {
                **scores, "submitted": float(env._closed), "inspection_calls": env._calls,
                "score": output.reward_score,
            }
            return output
        finally:
            _ENV.reset(token)
            # Release the trajectory's strong reference to its private source tree.
            env._workspace_lease = None

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination=False):
        # Bound each generation, as well as the total multi-turn response budget.
        remaining = self.response_length - len(agent_data.response_mask)
        params = {**sampling_params, "max_tokens": min(1024, max(1, remaining))}
        return await super()._handle_generating_state(agent_data, params, ignore_termination)

    async def _handle_processing_tools_state(self, agent_data):
        state = await super()._handle_processing_tools_state(agent_data)
        # A successful submit is terminal; do not spend tokens on a trailing answer.
        return AgentState.TERMINATED if _ENV.get()._closed else state

    async def _call_tool(self, tool_call, tools_kwargs, agent_data):
        name = tool_call.name
        env = _ENV.get()
        try:
            if name not in TOOL_NAMES:
                raise ValueError(f"Unknown tool {name}. Use one of {sorted(TOOL_NAMES)}.")
            args = json.loads(tool_call.arguments)
            if not isinstance(args, dict):
                raise ValueError("Tool arguments must be a JSON object")
            result = await asyncio.to_thread(getattr(env, name), **args)
        except (ValueError, TypeError, OSError, TimeoutError) as exc:
            result = f"Tool error: {exc}"
        return ToolResponse(text=str(result)), 0.0, {}
