# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Turn boundaries for the pinned text-only, non-thinking Gemma 4 template."""

from collections.abc import Mapping, Sequence
from typing import Any

import regex as re

REVISION = "2083adceb2a3df0465e6021e08a7196d21dbbb44"
# The pinned tokenizer's reserved text, including both sides of turn markers.
_SPECIAL = re.compile(r"<(?:\||\w+\|>|(?:bos|eos|pad|unk|mask)>)")
_ROLE = {"user": 2364, "assistant": 4368}
_GENERATION = [105, 4368, 107, 100, 45518, 107, 101]


def gemma_history_position(
    messages: Sequence[Mapping[str, Any]], end: int, ids: list[int]
) -> int | None:
    """Return the first dynamic turn's token offset, or defer to double rendering."""
    if ids[:2] != [2, 105] or ids[-7:] != _GENERATION:
        return None
    roles: list[int] = []
    boundary = 0
    for i, message in enumerate(messages):
        role = message["role"]
        if (
            role not in _ROLE
            or len(message) != 2
            or _SPECIAL.search(message["content"])
        ):
            return None
        # Consecutive assistant messages form one turn. A split inside that
        # turn requires re-tokenization of the possibly merged content.
        if role == "assistant" and roles and roles[-1] == _ROLE["assistant"]:
            if i == end:
                return None
            continue
        if i == end:
            boundary = len(roles)
        roles.append(_ROLE[role])

    # 105 opens each turn, 106 closes it, and 107 is a newline.
    if ids.count(105) != len(roles) + 1 or ids.count(106) != len(roles):
        return None
    pos = 1
    position = 0
    for i, role_id in enumerate(roles):
        if ids[pos : pos + 3] != [105, role_id, 107]:
            return None
        if i == boundary:
            position = pos
        pos = ids.index(105, pos + 1)
        if ids[pos - 2 : pos] != [106, 107]:
            return None
    return position
