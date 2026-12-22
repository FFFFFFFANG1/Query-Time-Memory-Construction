from __future__ import annotations

import shutil
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import TextIO


def _duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "--:--"
    value = int(seconds)
    hours, remainder = divmod(value, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


@dataclass(frozen=True)
class Lane:
    """One concurrently running episode, rendered as a line under the bar.

    A single completed-question counter cannot say whether an episode is still
    ingesting or already answering, and an ingest that spends an hour on one
    corpus would look identical to a stall. The stage plus the block or question
    counter is what makes the difference visible.
    """

    label: str
    stage: str
    done: int = 0
    total: int = 0
    unit: str = ""

    def with_counter(self, *, done: int, total: int, unit: str) -> "Lane":
        return Lane(
            label=self.label, stage=self.stage, done=done, total=total, unit=unit
        )

    def render(self, *, label_width: int, stage_width: int) -> str:
        if self.total > 0:
            digits = len(str(self.total))
            counter = f"{self.unit} {self.done:>{digits}}/{self.total}"
        else:
            counter = self.unit or "..."
        return (
            f"  {self.label:<{label_width}}  "
            f"{self.stage:<{stage_width}}  {counter}".rstrip()
        )


@dataclass
class TerminalProgress:
    """Small dependency-free terminal progress display with log-safe fallback.

    Thread-safe: worker threads report their own lane while the aggregate bar
    advances, so every method takes the same lock and re-renders under it.
    """

    label: str
    total: int
    initial: int = 0
    reused: int = 0
    stream: TextIO = sys.stderr
    min_interval: float = 0.2
    log_interval: float = 30.0
    max_lanes: int = 12
    completed: int = field(init=False)
    errors: int = 0
    started_at: float = field(default_factory=time.monotonic)
    _guard: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False
    )
    _lanes: dict[str, Lane] = field(default_factory=dict, init=False, repr=False)
    _counters: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _note: str = field(default="", init=False, repr=False)
    _last_render: float = 0.0
    _last_logged: int = -1
    _drawn: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self.total = max(0, int(self.total))
        self.completed = min(self.total, max(0, int(self.initial)))
        self.reused = max(0, int(self.reused))
        self.render(force=True)

    def update(self, *, benchmark: str = "", error: bool = False) -> None:
        with self._guard:
            self.completed = min(self.total, self.completed + 1)
            if error:
                self.errors += 1
            if benchmark:
                self._note = benchmark
            self.render(force=self.completed >= self.total)

    def set_counter(self, name: str, value: str) -> None:
        """Show `name=value` next to the bar, e.g. how many episodes are done."""

        with self._guard:
            self._counters[name] = value
            self.render()

    def set_lane(
        self,
        key: str,
        *,
        label: str,
        stage: str,
        done: int = 0,
        total: int = 0,
        unit: str = "",
    ) -> None:
        with self._guard:
            self._lanes[key] = Lane(
                label=label, stage=stage, done=done, total=total, unit=unit
            )
            self.render()

    def count_lane(
        self, key: str, *, stage: str, done: int, total: int, unit: str
    ) -> None:
        """Refresh one lane's counter, but only while it is still in `stage`.

        The participant is polled on its own schedule, so a reply can arrive
        after the episode has moved on; matching the stage keeps a stale ingest
        count from overwriting the question the episode is now answering.
        """

        with self._guard:
            lane = self._lanes.get(key)
            if lane is None or lane.stage != stage:
                return
            self._lanes[key] = lane.with_counter(done=done, total=total, unit=unit)
            self.render()

    def drop_lane(self, key: str) -> None:
        with self._guard:
            if self._lanes.pop(key, None) is not None:
                self.render()

    def render(self, *, benchmark: str = "", force: bool = False) -> None:
        with self._guard:
            if benchmark:
                self._note = benchmark
            now = time.monotonic()
            if not force and now - self._last_render < self.min_interval:
                return
            if not self.stream.isatty() and not self._should_log(now, force=force):
                return
            lines = self._lines(now)
            if self.stream.isatty():
                self._draw(lines)
            else:
                self.stream.write("\n".join(lines) + "\n")
                self._last_logged = self.completed
            self.stream.flush()
            self._last_render = now

    def close(self) -> None:
        with self._guard:
            self.render(force=True)
            if self.stream.isatty() and self._drawn:
                self.stream.write("\n")
                self.stream.flush()
            self._drawn = 0

    def _should_log(self, now: float, *, force: bool) -> bool:
        if force:
            return True
        if now - self._last_render >= self.log_interval:
            return True
        stride = max(1, self.total // 20)
        if self.completed == self._last_logged:
            return False
        return self.completed == self.total or not self.completed % stride

    def _lines(self, now: float) -> list[str]:
        elapsed = max(0.001, now - self.started_at)
        processed = max(0, self.completed - self.initial)
        rate = processed / elapsed
        eta = (self.total - self.completed) / rate if rate > 0 else None
        ratio = self.completed / self.total if self.total else 1.0
        width = 24
        filled = min(width, int(ratio * width))
        bar = "█" * filled + "░" * (width - filled)
        counters = [f"{name}={value}" for name, value in self._counters.items()]
        if self.reused:
            counters.append(f"reused={self.reused}")
        if self.errors:
            counters.append(f"errors={self.errors}")
        suffix = f" | {self._note}" if self._note else ""
        if counters:
            suffix += " | " + " ".join(counters)
        header = (
            f"{self.label} [{bar}] {self.completed}/{self.total} "
            f"{ratio * 100:5.1f}% | {rate:5.2f}/s | ETA {_duration(eta)}{suffix}"
        )
        return [header] + self._lane_lines()

    def _lane_lines(self) -> list[str]:
        lanes = list(self._lanes.values())
        if not lanes:
            return []
        shown = lanes[: max(1, self.max_lanes)]
        label_width = max(len(lane.label) for lane in shown)
        stage_width = max(len(lane.stage) for lane in shown)
        lines = [
            lane.render(label_width=label_width, stage_width=stage_width)
            for lane in shown
        ]
        hidden = len(lanes) - len(shown)
        if hidden > 0:
            lines.append(f"  ... {hidden} more running")
        return lines

    def _draw(self, lines: list[str]) -> None:
        # Wrapped lines would break the cursor arithmetic on the next redraw, so
        # each line is cut to the terminal width instead.
        columns = max(40, shutil.get_terminal_size((120, 24)).columns) - 1
        clipped = [line[:columns] for line in lines]
        if self._drawn:
            if self._drawn > 1:
                self.stream.write(f"\033[{self._drawn - 1}A")
            self.stream.write("\r")
        self.stream.write("\033[J" + "\n".join(clipped))
        self._drawn = len(clipped)


__all__ = ["Lane", "TerminalProgress"]
