# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-input-kind delay caps: a delay before a user-input turn and one before a tool-result turn clamp to their own caps."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pytest import param

from aiperf.common.enums import TurnInputKind
from aiperf.dataset.loader._delay_cap import DelayCapTracker
from aiperf.dataset.loader.weka_trace import WekaTraceLoader
from aiperf.dataset.loader.weka_trace_models import WekaNormalRequest
from tests.unit.dataset.loader._shared_helpers import _mk_user_config, _stub_loader
from tests.unit.dataset.loader.test_weka_tool_turn_detection import (
    _HAIKU,
    _req,
    _run_pool_inproc,
    _trace,
    _write_trace,
)

USER = TurnInputKind.USER_INPUT
TOOL = TurnInputKind.TOOL_RESULT


class TestDelayCapTracker:
    @pytest.mark.parametrize(
        ("cap", "user", "tool", "kind", "expected"),
        [
            param(None, None, None, USER, None, id="no-caps"),
            param(None, 30.0, 60.0, USER, 30.0, id="user-cap"),
            param(None, 30.0, 60.0, TOOL, 60.0, id="tool-cap"),
            param(None, 30.0, 60.0, "tool_result", 60.0, id="kind-as-string"),
            param(None, 30.0, 60.0, None, None, id="unknown-kind-uncapped"),
            param(45.0, 30.0, 60.0, USER, 30.0, id="kind-cap-below-general"),
            param(45.0, 30.0, 60.0, TOOL, 45.0, id="general-cap-below-kind"),
            param(45.0, 30.0, 60.0, None, 45.0, id="unknown-kind-general-cap"),
            param(45.0, None, None, TOOL, 45.0, id="general-cap-only"),
        ],
    )
    def test_cap_for(self, cap, user, tool, kind, expected) -> None:
        tracker = DelayCapTracker(
            cap, user_input_cap_seconds=user, tool_result_cap_seconds=tool
        )
        assert tracker.cap_for(kind) == expected

    def test_clamp_counts_each_kind_against_its_cap(self) -> None:
        tracker = DelayCapTracker(
            None, user_input_cap_seconds=30.0, tool_result_cap_seconds=60.0
        )
        assert tracker.clamp(7_200_000.0, USER) == 30_000.0
        assert tracker.clamp(1_800_000.0, TOOL) == 60_000.0
        assert tracker.clamp(45_000.0, TOOL) == 45_000.0
        assert tracker.clamp(90_000.0, None) == 90_000.0
        assert tracker.capped_count == 2
        assert tracker.uncapped_huge_count == 1
        assert tracker.max_observed_ms == 7_200_000.0

    @pytest.mark.parametrize(
        ("cap", "user", "tool", "expected"),
        [
            param(10.0, None, None, "10.0s", id="general-only"),
            param(
                None,
                30.0,
                60.0,
                "their caps (user input 30.0s, tool result 60.0s)",
                id="kind-caps",
            ),
            param(
                45.0,
                30.0,
                None,
                "their caps (inter-turn 45.0s, user input 30.0s)",
                id="general-and-user",
            ),
        ],
    )
    def test_summary_names_the_caps(self, cap, user, tool, expected) -> None:
        tracker = DelayCapTracker(
            cap, user_input_cap_seconds=user, tool_result_cap_seconds=tool
        )
        assert tracker._caps_description() == expected


def _sub(t: float, duration_s: float, requests: list[dict]) -> dict:
    return {
        "t": t,
        "type": "subagent",
        "agent_id": "agent_001",
        "subagent_type": "Explore",
        "duration_ms": duration_s * 1000.0,
        "total_tokens": 100,
        "tool_use_count": 1,
        "status": "completed",
        "requests": requests,
        "models": [_HAIKU],
        "tool_tokens": 0,
        "system_tokens": 0,
    }


def _long_gap_trace(trace_id: str) -> dict:
    """Minutes-long tool-result and user-input gaps on the parent and in a subagent, plus one unclassified turn."""
    sub = _sub(
        700.0,
        2100.0,
        [
            _req(
                t=0.0,
                hash_ids=[50, 51],
                input_types=["text"],
                stop="tool_use",
                model=_HAIKU,
            ),
            _req(
                t=900.0,
                hash_ids=[50, 51, 52],
                input_types=["tool_result"],
                stop="end_turn",
                model=_HAIKU,
            ),
            _req(
                t=2000.0, hash_ids=[50, 51, 52, 53], input_types=["text"], model=_HAIKU
            ),
        ],
    )
    return _trace(
        trace_id,
        [
            _req(t=0.0, hash_ids=[1, 2], input_types=["text"], stop="tool_use"),
            _req(
                t=600.0,
                hash_ids=[1, 2, 3],
                input_types=["tool_result"],
                stop="end_turn",
            ),
            sub,
            _req(
                t=3000.0, hash_ids=[1, 2, 3, 4], input_types=["text"], stop="tool_use"
            ),
            _req(t=3500.0, hash_ids=[1, 2, 3, 4, 5], input_types=["tool_result"]),
            _req(t=3600.0, hash_ids=[1, 2, 3, 4, 5, 6]),
        ],
    )


def _turns(tmp_path, **caps) -> dict[str, list]:
    loader = WekaTraceLoader(
        filename=_write_trace(tmp_path, _long_gap_trace("trace_gap")),
        run=_mk_user_config(**caps),
    )
    _stub_loader(loader)
    convs = loader.convert_to_conversations(loader.load_dataset())
    return {c.session_id: c.turns for c in convs}


def _expected(raw: dict[str, list], tracker: DelayCapTracker) -> dict[str, list]:
    def capped(turn):
        if turn.delay is None:
            return None
        cap = tracker.cap_for(turn.input_kind)
        return turn.delay if cap is None else min(turn.delay, cap * 1000.0)

    return {sid: [capped(t) for t in turns] for sid, turns in raw.items()}


@pytest.mark.parametrize(
    "caps",
    [
        param(
            {
                "user_input_delay_cap_seconds": 30.0,
                "tool_result_delay_cap_seconds": 60.0,
            },
            id="kind-caps",
        ),
        param(
            {
                "inter_turn_delay_cap_seconds": 45.0,
                "user_input_delay_cap_seconds": 30.0,
                "tool_result_delay_cap_seconds": 60.0,
            },
            id="kind-and-general-caps",
        ),
        param({"tool_result_delay_cap_seconds": 60.0}, id="tool-cap-only"),
    ],
)
def test_serial_loader_clamps_each_turn_to_its_kind_cap(tmp_path, caps) -> None:
    raw = _turns(tmp_path)
    kinds = {sid: [t.input_kind for t in turns] for sid, turns in raw.items()}
    assert kinds == {
        "trace_gap": [USER, TOOL, USER, TOOL, None],
        "trace_gap::sa:agent_001": [USER, TOOL, USER],
    }
    # Every gap after the first turn is longer than any cap below.
    assert all(t.delay > 90_000.0 for turns in raw.values() for t in turns[1:])

    tracker = DelayCapTracker(
        caps.get("inter_turn_delay_cap_seconds"),
        user_input_cap_seconds=caps.get("user_input_delay_cap_seconds"),
        tool_result_cap_seconds=caps.get("tool_result_delay_cap_seconds"),
    )
    capped = {
        sid: [t.delay for t in turns] for sid, turns in _turns(tmp_path, **caps).items()
    }
    assert capped == _expected(raw, tracker)
    assert capped != {sid: [t.delay for t in turns] for sid, turns in raw.items()}


def test_parallel_reconstruction_clamps_like_serial(tmp_path) -> None:
    loader = WekaTraceLoader(
        filename=_write_trace(tmp_path, _long_gap_trace("trace_gapp")),
        run=_mk_user_config(
            user_input_delay_cap_seconds=30.0, tool_result_delay_cap_seconds=60.0
        ),
    )
    _stub_loader(loader)
    data = loader.load_dataset()
    plans = loader._build_reconstruction_plans(data)
    common = dict(
        parent_plans=plans.parent_plans,
        child_plans=plans.child_plans,
        data=data,
        ignore_delays=False,
        think_time_only=False,
        cap_seconds=None,
        t_start=0.0,
        model_map_per_trace={
            tid: loader._build_model_map(wekas[0]) for tid, wekas in data.items()
        },
        metric_values_by_trace=loader._build_shared_metric_values(
            plans.parent_plans, plans.child_plans, plans.flat_plans
        ),
        flat_plans=plans.flat_plans,
    )
    serial = loader._reconstruct_serial(dropped_per_trace={}, **common)
    with (
        patch(
            "aiperf.dataset.loader.weka_parallel_convert.run_parallel_weka_reconstruction",
            side_effect=lambda tasks, **kw: _run_pool_inproc(tasks, **kw),
        ),
        patch(
            "aiperf.dataset.loader.weka_parallel_convert.Tokenizer.from_pretrained",
            return_value=loader.prompt_generator.tokenizer,
        ),
    ):
        parallel = loader._reconstruct_parallel(configured_workers=1, **common)

    s = {c.session_id: [t.delay for t in c.turns] for c in serial}
    p = {c.session_id: [t.delay for t in c.turns] for c in parallel}
    assert s == p
    assert 30_000.0 in s["trace_gapp"] and 60_000.0 in s["trace_gapp"]
    assert s["trace_gapp::sa:agent_001"][1:] == [60_000.0, 30_000.0]


def test_flat_chain_turn_clamps_to_its_kind_cap(tmp_path) -> None:
    loader = WekaTraceLoader(
        filename=_write_trace(tmp_path, _long_gap_trace("trace_flat")),
        run=_mk_user_config(
            user_input_delay_cap_seconds=30.0, tool_result_delay_cap_seconds=60.0
        ),
    )
    reqs = [
        WekaNormalRequest.model_validate(_req(t=0.0, hash_ids=[1])),
        WekaNormalRequest.model_validate(_req(t=1000.0, hash_ids=[1, 2])),
    ]
    fp = SimpleNamespace(requests=list(enumerate(reqs)))

    def delay(kind):
        return loader._flat_turn_timing(
            fp=fp, k=1, req=reqs[1], think_time_only=False, input_kind=kind
        )[1]

    assert delay(USER) == 30_000.0
    assert delay(TOOL) == 60_000.0
    assert delay(None) == 999_000.0
