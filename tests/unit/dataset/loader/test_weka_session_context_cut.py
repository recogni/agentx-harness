# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`--max-session-context-tokens`: a session ends before its first request whose context exceeds the budget."""

from __future__ import annotations

import pytest

from aiperf.common.exceptions import DatasetLoaderError
from aiperf.dataset.loader.weka_trace import (
    WekaTraceLoader,
    _cut_session_to_context,
    _trace_peak_context_length,
)
from aiperf.dataset.loader.weka_trace_models import WekaSubagentEntry, WekaTrace
from tests.unit.dataset.loader._shared_helpers import _mk_user_config, _stub_loader
from tests.unit.dataset.loader.test_weka_tool_turn_detection import (
    _HAIKU,
    _req,
    _trace,
    _write_trace,
)


def _sub(agent_id: str, t: float, requests: list[dict]) -> dict:
    return {
        "t": t,
        "type": "subagent",
        "agent_id": agent_id,
        "subagent_type": "Explore",
        "duration_ms": 1000,
        "total_tokens": 100,
        "tool_use_count": 1,
        "status": "completed",
        "requests": requests,
        "models": [_HAIKU],
        "tool_tokens": 0,
        "system_tokens": 0,
    }


def _blocks(n: int, base: int = 1) -> list[int]:
    """`n` hash blocks, i.e. `64 * n` input tokens."""
    return list(range(base, base + n))


def _sub_req(t: float, n: int, out: int = 10) -> dict:
    return _req(t=t, hash_ids=_blocks(n, base=50), out=out, model=_HAIKU)


def _weka(requests: list[dict]) -> WekaTrace:
    return WekaTrace.model_validate(_trace("trace_cut", requests))


def _shape(trace: WekaTrace | None) -> list:
    """Each parent request's input length, and each subagent's inner input lengths."""
    if trace is None:
        return None
    return [
        [r.input_length for r in req.requests]
        if isinstance(req, WekaSubagentEntry)
        else req.input_length
        for req in trace.requests
    ]


def test_session_within_budget_is_returned_unchanged() -> None:
    trace = _weka([_req(t=0.0, hash_ids=_blocks(2)), _req(t=1.0, hash_ids=_blocks(3))])
    assert _cut_session_to_context(trace, 64 * 3 + 10) is trace


def test_session_ends_before_its_first_request_over_budget() -> None:
    trace = _weka(
        [
            _req(t=0.0, hash_ids=_blocks(2)),
            _req(t=1.0, hash_ids=_blocks(3)),
            _req(t=2.0, hash_ids=_blocks(5)),
            # Fits again, but the session has already ended.
            _req(t=3.0, hash_ids=_blocks(1, base=90)),
        ]
    )
    assert _shape(_cut_session_to_context(trace, 250)) == [128, 192]


def test_session_whose_first_request_is_over_budget_is_dropped() -> None:
    trace = _weka([_req(t=0.0, hash_ids=_blocks(4)), _req(t=1.0, hash_ids=_blocks(5))])
    assert _cut_session_to_context(trace, 200) is None


def test_parent_requests_count_output_capped_at_max_osl() -> None:
    trace = _weka([_req(t=0.0, hash_ids=_blocks(2), out=1000)])
    assert _cut_session_to_context(trace, 200) is None
    assert _shape(_cut_session_to_context(trace, 200, max_osl=10)) == [128]


def test_subagents_are_truncated_or_dropped_with_the_session() -> None:
    trace = _weka(
        [
            _req(t=0.0, hash_ids=_blocks(2)),
            _sub("agent_fits", 0.5, [_sub_req(0.0, 2), _sub_req(0.1, 3)]),
            _sub(
                "agent_cut", 1.0, [_sub_req(0.0, 2), _sub_req(0.1, 5), _sub_req(0.2, 2)]
            ),
            _sub("agent_over", 1.5, [_sub_req(0.0, 5)]),
            _req(t=2.0, hash_ids=_blocks(3)),
            _req(t=3.0, hash_ids=_blocks(5)),
            _sub("agent_after", 3.5, [_sub_req(0.0, 1)]),
        ]
    )
    cut = _cut_session_to_context(trace, 250)
    assert _shape(cut) == [128, [128, 192], [128], 192]
    assert [r.agent_id for r in cut.requests if isinstance(r, WekaSubagentEntry)] == [
        "agent_fits",
        "agent_cut",
    ]
    assert _trace_peak_context_length(cut) <= 250


def test_subagent_requests_count_their_full_output() -> None:
    trace = _weka(
        [
            _req(t=0.0, hash_ids=_blocks(2)),
            _sub("agent_long_out", 0.5, [_sub_req(0.0, 2, out=1000)]),
        ]
    )
    assert _shape(_cut_session_to_context(trace, 200, max_osl=10)) == [128]


def _loader_trace() -> dict:
    return _trace(
        "trace_cutl",
        [
            _req(t=0.0, hash_ids=_blocks(2)),
            _sub("agent_kept", 0.5, [_sub_req(0.0, 2)]),
            _req(t=2.0, hash_ids=_blocks(3)),
            _req(t=3.0, hash_ids=_blocks(8)),
            _sub("agent_after", 3.5, [_sub_req(0.0, 1)]),
            _req(t=5.0, hash_ids=_blocks(9)),
        ],
    )


def _sessions(tmp_path, **config) -> dict[str, int]:
    loader = WekaTraceLoader(
        filename=_write_trace(tmp_path, _loader_trace()), run=_mk_user_config(**config)
    )
    _stub_loader(loader)
    convs = loader.convert_to_conversations(loader.load_dataset())
    return {c.session_id: len(c.turns) for c in convs}


def test_loader_cuts_sessions_and_drops_subagents_after_the_cut(tmp_path) -> None:
    assert _sessions(tmp_path) == {
        "trace_cutl": 4,
        "trace_cutl::sa:agent_kept": 1,
        "trace_cutl::sa:agent_after": 1,
    }
    assert _sessions(tmp_path, max_session_context_tokens=300) == {
        "trace_cutl": 2,
        "trace_cutl::sa:agent_kept": 1,
    }


def test_max_context_length_selects_the_cut_sessions(tmp_path) -> None:
    # The uncut session peaks at 9 blocks, over --max-context-length.
    with pytest.raises(DatasetLoaderError, match="No eligible traces"):
        _sessions(tmp_path, max_context_length=300)
    assert _sessions(
        tmp_path, max_context_length=300, max_session_context_tokens=300
    ) == {"trace_cutl": 2, "trace_cutl::sa:agent_kept": 1}


def _row(trace_id: str, inputs: list[int]) -> dict:
    return {
        "id": trace_id,
        "models": ["m"],
        "block_size": 64,
        "hash_id_scope": "local",
        "requests": [
            {"t": float(k), "type": "n", "model": "m", "in": n, "out": 1}
            for k, n in enumerate(inputs)
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "max_context_length", [None, 150], ids=["load-all", "filter-then-cap"]
)
async def test_hf_loader_cuts_sessions_before_selecting_them(
    max_context_length,
) -> None:
    from unittest.mock import AsyncMock, MagicMock, patch

    from aiperf.dataset.loader.semianalysis_cc_traces_weka import (
        SemiAnalysisCCTracesWekaLoader,
    )
    from tests.unit.dataset.loader.conftest import make_weka_run

    loader = SemiAnalysisCCTracesWekaLoader(
        run=make_weka_run(
            model_names=["test-model"],
            max_context_length=max_context_length,
            max_session_context_tokens=150,
        ),
        hf_dataset_name="semianalysisai/cc-traces-weka-no-subagents-051826",
        hf_split="train",
        prompt_generator=MagicMock(),
        default_block_size=64,
    )
    rows = [
        _row("fits", [10, 20]),
        _row("cut", [10, 100, 500, 20]),
        _row("over", [500]),
    ]
    with patch(
        "aiperf.dataset.loader.semianalysis_cc_traces_weka.BaseHFDatasetLoader.load_dataset",
        new=AsyncMock(return_value={"dataset": rows}),
    ):
        result = await loader.load_dataset()

    assert {
        trace_id: [r.input_length for r in traces[0].requests]
        for trace_id, traces in result.items()
    } == {"fits": [10, 20], "cut": [10, 100]}
