"""Terminal view of a saved optimisation run."""

from __future__ import annotations

import sys
from contextlib import suppress
from textwrap import TextWrapper
from typing import TYPE_CHECKING

try:
    import curses
except ImportError:
    curses = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from adapt_agent.cli.run_inspection import SavedRun


class RunScreen:
    def __init__(self, run: SavedRun):
        self.run = run
        self.show_trials = False
        self.trial = 0
        self.offset = 0

    def contents(self) -> str:
        if self.show_trials:
            return self.run.trial_details(self.trial)
        return self.run.overview()

    def draw(self, screen: curses.window) -> int:
        height, width = screen.getmaxyx()
        screen.erase()
        if height < 5 or width < 4:
            screen.refresh()
            return 1
        count = len(self.run.history.trials)
        overview_tab = " Overview "
        trials_tab = f" Trials {self.trial + 1}/{count} " if count else " Trials "
        screen.addnstr(0, 0, " ADAPT / Optimisation ".ljust(width - 1), width - 1, curses.A_REVERSE)
        screen.addnstr(1, 0, overview_tab, width - 1, 0 if self.show_trials else curses.A_BOLD)
        if width > len(overview_tab) + 1:
            screen.addnstr(
                1,
                len(overview_tab),
                trials_tab,
                width - 1 - len(overview_tab),
                curses.A_BOLD if self.show_trials else 0,
            )
        page = height - 4
        wrapper = TextWrapper(width=width - 2)
        lines = [
            part for line in self.contents().splitlines() for part in wrapper.wrap(line) or [""]
        ]
        self.offset = min(self.offset, max(0, len(lines) - page))
        for row, line in enumerate(lines[self.offset : self.offset + page], start=3):
            screen.addnstr(row, 1, line, width - 2)
        footer = " Tab Switch  Left/Right Trial  Up/Down Scroll  PgUp/PgDn Page  q Quit "
        screen.addnstr(height - 1, 0, footer, width - 1, curses.A_REVERSE)
        screen.refresh()
        return page

    def interact(self, screen: curses.window) -> None:
        with suppress(curses.error):
            curses.curs_set(0)
        page = 1
        while True:
            with suppress(curses.error):
                page = self.draw(screen)
            key = screen.getch()
            if key in (ord("q"), ord("Q"), 27):
                return
            self.navigate(key, page)

    def navigate(self, key: int, page: int) -> None:
        count = len(self.run.history.trials)
        if key == ord("\t"):
            self.show_trials = not self.show_trials
            self.offset = 0
        elif self.show_trials and count and key in (curses.KEY_LEFT, curses.KEY_RIGHT):
            step = 1 if key == curses.KEY_RIGHT else -1
            self.trial = min(max(0, self.trial + step), count - 1)
            self.offset = 0
        else:
            steps = {
                curses.KEY_UP: -1,
                curses.KEY_DOWN: 1,
                curses.KEY_PPAGE: -page,
                curses.KEY_NPAGE: page,
            }
            self.offset = max(0, self.offset + steps.get(key, 0))


def display(run: SavedRun) -> None:
    if curses is None or not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise RuntimeError("Interactive mode needs a terminal with curses support. Use --plain.")
    try:
        curses.wrapper(RunScreen(run).interact)
    except curses.error as exc:
        raise RuntimeError("Could not open the terminal. Use --plain.") from exc
