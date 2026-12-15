"""Inter-turn delay clamping + a sanity warning for absurd uncapped delays.

The clamp is opt-in (`--inter-turn-delay-cap-seconds`, and per turn input
kind `--user-input-delay-cap-seconds` / `--tool-result-delay-cap-seconds`).
The sanity warning is always-on: when an authored delay exceeds
:data:`UNCAPPED_DELAY_WARN_MS` and no cap applies to it, the loader emits a
single warning at load time so a typo doesn't silently hang the run for
hours/days.
"""

from __future__ import annotations

import math

from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.common.enums import TurnInputKind

# Threshold (ms) above which an UNCAPPED delay triggers a load-time warning.
# Chosen at 60s: anything longer than a minute almost certainly isn't what
# the author meant on a per-turn basis, and silently waiting that long when
# the cap is unset is a known footgun (multi-day "hangs" from typos).
UNCAPPED_DELAY_WARN_MS: float = 60_000.0


def clamp_inter_turn_delay_ms(
    delay_ms: float | None, cap_seconds: float | None
) -> float | None:
    """Clamp ``delay_ms`` to at most ``cap_seconds * 1000`` ms.

    Returns the input unchanged when either value is ``None`` or when the
    delay is already at or below the cap. Negative values pass through
    unchanged. Non-finite values (NaN / ±Inf) map to ``None`` (absent delay),
    matching timestamp scrubbing elsewhere.
    """
    if delay_ms is None:
        return None
    if not math.isfinite(delay_ms):
        return None
    if cap_seconds is None:
        return delay_ms
    cap_ms = cap_seconds * 1000.0
    if delay_ms > cap_ms:
        return cap_ms
    return delay_ms


class DelayCapTracker:
    """Per-loader counter that clamps inter-turn delays and logs a summary.

    Note: not a settable cap value — a stateful clamp+counter+summary helper.

    Subscribers call :meth:`clamp` on every per-turn delay value (ms or
    ``None``); the tracker returns the clamped value, increments the
    capped-count when clamping actually fires, and records the largest
    pre-clamp delay seen. Loaders call :meth:`log_summary` once after a
    load completes to emit a single info-level summary if any clamp
    happened, or a warning if an absurd delay slipped through with no cap.
    """

    __slots__ = (
        "cap_seconds",
        "capped_count",
        "max_observed_ms",
        "non_finite_count",
        "tool_result_cap_seconds",
        "uncapped_huge_count",
        "user_input_cap_seconds",
    )

    def __init__(
        self,
        cap_seconds: float | None,
        *,
        user_input_cap_seconds: float | None = None,
        tool_result_cap_seconds: float | None = None,
    ) -> None:
        """Initialize with optional caps (seconds); `None` disables a cap.

        `cap_seconds` applies to every delay. The kind caps apply on top of
        it to the delays before turns of that :class:`TurnInputKind`, so such
        a delay is clamped to the smaller of the two.
        """
        self.cap_seconds = cap_seconds
        self.user_input_cap_seconds = user_input_cap_seconds
        self.tool_result_cap_seconds = tool_result_cap_seconds
        self.capped_count = 0
        self.max_observed_ms = 0.0
        self.non_finite_count = 0
        self.uncapped_huge_count = 0

    def cap_for(self, kind: TurnInputKind | str | None) -> float | None:
        """The cap (seconds) on a delay before a turn of input `kind`.

        The smaller of `cap_seconds` and the kind's own cap; `None` when
        neither is set. A turn of unknown kind takes `cap_seconds` alone.
        """
        if kind == TurnInputKind.USER_INPUT:
            kind_cap = self.user_input_cap_seconds
        elif kind == TurnInputKind.TOOL_RESULT:
            kind_cap = self.tool_result_cap_seconds
        else:
            kind_cap = None
        caps = [cap for cap in (self.cap_seconds, kind_cap) if cap is not None]
        return min(caps) if caps else None

    def clamp(
        self, delay_ms: float | None, kind: TurnInputKind | str | None = None
    ) -> float | None:
        """Return `delay_ms` clamped to the cap for a turn of input `kind`.

        Updates the counters. The cap is :meth:`cap_for` `kind`.
        Returns ``None`` when ``delay_ms`` is ``None``. Non-finite values
        (NaN / ±Inf) map to ``None`` and increment ``non_finite_count`` so
        :meth:`log_summary` can warn. When no cap applies the
        input passes through unchanged but ``max_observed_ms`` and
        ``uncapped_huge_count`` still update so :meth:`log_summary` can
        warn about absurd uncapped delays. Negative values pass through
        unchanged (matching :func:`clamp_inter_turn_delay_ms`) and do not
        count toward any tracker.
        """
        if delay_ms is None:
            return None
        if not math.isfinite(delay_ms):
            self.non_finite_count += 1
            return None
        if delay_ms < 0:
            return delay_ms
        if delay_ms > self.max_observed_ms:
            self.max_observed_ms = float(delay_ms)
        cap_seconds = self.cap_for(kind)
        if cap_seconds is None:
            if delay_ms > UNCAPPED_DELAY_WARN_MS:
                self.uncapped_huge_count += 1
            return delay_ms
        cap_ms = cap_seconds * 1000.0
        if delay_ms > cap_ms:
            self.capped_count += 1
            return cap_ms
        return delay_ms

    def _caps_description(self) -> str:
        """The caps that are set, as the summary names them."""
        if self.user_input_cap_seconds is None and self.tool_result_cap_seconds is None:
            return f"{self.cap_seconds}s"
        named = (
            ("inter-turn", self.cap_seconds),
            ("user input", self.user_input_cap_seconds),
            ("tool result", self.tool_result_cap_seconds),
        )
        return (
            "their caps ("
            + ", ".join(f"{name} {cap}s" for name, cap in named if cap is not None)
            + ")"
        )

    def reset(self) -> None:
        """Zero per-load counters (cap value untouched)."""
        self.capped_count = 0
        self.max_observed_ms = 0.0
        self.non_finite_count = 0
        self.uncapped_huge_count = 0

    def log_summary(self, *, logger_name: str) -> None:
        """Emit one log line if either the clamp fired or a huge uncapped
        delay was observed; otherwise no-op."""
        log = AIPerfLogger(logger_name)
        if self.non_finite_count > 0:
            log.warning(
                f"Scrubbed {self.non_finite_count:,} non-finite inter-turn "
                f"delay(s) to None (NaN/Inf)"
            )
        if self.capped_count > 0:
            log.info(
                f"Capped {self.capped_count:,} inter-turn delays exceeding "
                f"{self._caps_description()} (max observed: "
                f"{self.max_observed_ms:,.1f} ms)"
            )
        if self.uncapped_huge_count > 0:
            log.warning(
                f"Authored inter-turn delay exceeds {UNCAPPED_DELAY_WARN_MS / 1000.0:.0f}s "
                f"on {self.uncapped_huge_count:,} turn(s) (max observed: "
                f"{self.max_observed_ms:,.1f} ms). The benchmark will sleep for "
                f"that long before dispatching. Pass --inter-turn-delay-cap-seconds "
                f"to clamp, or fix the authored delay."
            )
