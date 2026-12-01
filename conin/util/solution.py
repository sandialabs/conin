from math import nan
from dataclasses import dataclass
from typing import Any


@dataclass
class MPESolution:

    states: dict[Any, Any] | None = None
    log_value: float = nan
