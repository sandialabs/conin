"""The ``progress=True`` output of the query methods."""

import re
import time


class Progress:
    """Print progress lines, each with the seconds since the query started.

    ``Progress(False)`` prints nothing, so code calls it without checking
    whether progress is on:

    >>> from conin.util.progress import Progress
    >>> progress = Progress(False)
    >>> progress("Solving")
    """

    def __init__(self, on: bool) -> None:
        self.on = on
        self._start = time.perf_counter()

    def __call__(self, message: str) -> None:
        """Print ``message`` if progress is on."""
        if self.on:
            elapsed = time.perf_counter() - self._start
            print(f"[{elapsed:8.2f} s] {message}", flush=True)


def messages(output: str) -> list[str]:
    """The messages of the progress lines in ``output`` (printed text), without their times.

    >>> from conin.util.progress import messages
    >>> messages("[    0.01 s] Solving\nother text\n[    0.02 s] Solved: optimal\n")
    ['Solving', 'Solved: optimal']
    """
    return [line.split("] ", 1)[1] for line in output.splitlines() if _LINE.match(line)]


_LINE = re.compile(r"\[ *[0-9.]+ s\] ")


def plural(n: int, noun: str) -> str:
    """``"1 solution"``, ``"2 solutions"``: ``n`` and ``noun``, plural unless ``n == 1``.

    >>> from conin.util.progress import plural
    >>> plural(1, "solution"), plural(3, "solution")
    ('1 solution', '3 solutions')
    """
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


#: A ``Progress`` that prints nothing, for callers that have none.
QUIET = Progress(False)
