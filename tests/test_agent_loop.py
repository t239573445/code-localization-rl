"""CPU integration tests against installed verl; runnable without pytest."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from importlib.util import find_spec

if find_spec("verl") is None:
    raise unittest.SkipTest("Install veRL for agent loop tests")

import numpy as np
import torch

from src.agent_loop import LocalizationAgentLoop, _ENV
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, AgentLoopMetrics
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop, AgentState
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage


class TestAgentLoop(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_trajectories_keep_sources_and_rewards_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tasks = {}
            for name in ("one", "two"):
                repo = root / name
                repo.mkdir()
                (repo / "constants.py").write_text(f"VALUE = '{name}'\n")
                tasks[name] = {"task_id": name, "workspace": name, "repo": name, "split": "train",
                               "file_changes": [{"file": "constants.py", "changes": {}}]}
            entered = asyncio.Event()
            arrivals = []

            async def fake_rollout(loop, sampling_params, priority=0, **kwargs):
                task_id = kwargs["task_id"]
                arrivals.append(task_id)
                if len(arrivals) == 2:
                    entered.set()
                await entered.wait()
                result, _, _ = await loop._call_tool(SimpleNamespace(
                    name="read_lines", arguments=json.dumps({"path": "constants.py", "start": 1, "end": 2})), {}, None)
                self.assertIn(task_id, result.text)
                invalid, _, _ = await loop._call_tool(SimpleNamespace(
                    name="search", arguments="not-json"), {}, None)
                self.assertIn("Tool error", invalid.text)
                # One trajectory submits; the other times out without a submission.
                if task_id == "one":
                    result, _, _ = await loop._call_tool(SimpleNamespace(
                        name="submit", arguments=json.dumps({"locations": [{"file": "constants.py"}]})), {}, None)
                    self.assertIn("recorded", result.text)
                async def parent_process(*args):
                    return AgentState.GENERATING
                with patch.object(ToolAgentLoop, "_handle_processing_tools_state", parent_process):
                    state = await loop._handle_processing_tools_state(None)
                    self.assertEqual(state, AgentState.TERMINATED if task_id == "one" else AgentState.GENERATING)
                return AgentLoopOutput(prompt_ids=[1], response_ids=[2, 3, 4, 5],
                                       response_mask=[1, 1, 0, 0], metrics=AgentLoopMetrics())

            with patch("src.environment.ROOT", root), \
                 patch("src.agent_loop.task_store", return_value=SimpleNamespace(tasks=tasks)), \
                 patch.dict("os.environ", {"LOCALIZATION_RUN_DIR": str(root / "run")}), \
                 patch.object(ToolAgentLoop, "run", fake_rollout):
                loop = object.__new__(LocalizationAgentLoop)
                one, two = await asyncio.gather(loop.run({}, task_id="one"), loop.run({}, task_id="two"))
            self.assertEqual((one.reward_score, two.reward_score), (1.0, 0.0))
            for output, submitted in ((one, 1.0), (two, 0.0)):
                info = output.extra_fields["reward_extra_info"]
                self.assertEqual(info["submitted"], submitted)
                # Only read_lines used the inspection budget.
                self.assertEqual(info["inspection_calls"], 1)
                self.assertEqual(info["file_f1"], output.reward_score)
            # A terminal reward may sit on a tool token. GRPO must still use it,
            # while assigning zero policy advantage to all tool-response tokens.
            encoded = [one.as_dict(), two.as_dict()]
            advantages, _ = compute_grpo_outcome_advantage(
                torch.stack([o["rm_scores"] for o in encoded]),
                torch.stack([o["response_mask"] for o in encoded]),
                np.array(["same_prompt", "same_prompt"]), norm_adv_by_std_in_grpo=False,
            )
            torch.testing.assert_close(advantages, torch.tensor([[.5, .5, 0., 0.], [-.5, -.5, 0., 0.]]))
            with self.assertRaises(LookupError):
                _ENV.get()


if __name__ == "__main__":
    unittest.main()
