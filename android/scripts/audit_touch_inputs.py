#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit pipeline input actions for Android touch coverage.

The Android client only accepts touch.  This script scans every pipeline JSON
and reports:

* ClickKey / KeyDown / KeyUp keys that have no mapping in TouchKeyMap.java
* remaining mouse-style Scroll / MouseMove / RelativeMove actions
* native Swipe / LongPress nodes (these already take the touch path)
* Windows-only keys used by desktop-disabled tasks (reported, not failed)

Run after an upstream sync:

    python android/scripts/audit_touch_inputs.py
    python android/scripts/audit_touch_inputs.py --strict
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "assets" / "resource" / "base" / "pipeline"

# Windows VK codes used by the desktop pipelines.
VK_NAMES = {
    0x01: "LButton",
    0x02: "RButton",
    0x04: "MButton",
    0x08: "Backspace",
    0x09: "Tab",
    0x0D: "Enter",
    0x10: "Shift",
    0x11: "Ctrl",
    0x12: "Alt",
    0x1B: "Esc",
    0x20: "Space",
    0x25: "Left",
    0x26: "Up",
    0x27: "Right",
    0x28: "Down",
    0x2E: "Delete",
    0x30: "0",
    0x31: "1",
    0x32: "2",
    0x33: "3",
    0x34: "4",
    0x46: "F",
    0x45: "E",
    0x51: "Q",
    0x4D: "M",
    0x4A: "J",
    0x54: "T",
    0x52: "R",
    0x47: "G",
    0x42: "B",
    0x43: "C",
    0x41: "A",
    0x44: "D",
    0x53: "S",
    0x57: "W",
    0x70: "F1",
    0x71: "F2",
    0x72: "F3",
    0x73: "F4",
    0x74: "F5",
}

# Keys TouchKeyMap.java translates into a tap / joystick / dodge.
TOUCH_MAPPED = {
    0x01,  # LButton -> normal attack
    0x02,  # RButton -> dodge
    0x0D,  # Enter -> chat
    0x1B,  # Esc -> phone menu / close fallback
    0x20,  # Space -> jump
    0x25,  # Left -> joystick
    0x26,  # Up -> joystick
    0x27,  # Right -> joystick
    0x28,  # Down -> joystick
    0x31,  # 1 -> party member 1
    0x32,  # 2 -> party member 2
    0x33,  # 3 -> party member 3
    0x34,  # 4 -> intentionally consumed (mobile only has 1/2/3)
    0x41,  # A -> joystick
    0x42,  # B -> bag
    0x43,  # C -> characters
    0x44,  # D -> joystick
    0x45,  # E -> skill
    0x46,  # F -> interact
    0x47,  # G -> aim
    0x4A,  # J -> quests
    0x4D,  # M -> map
    0x51,  # Q -> ultimate
    0x52,  # R -> weapon skill
    0x53,  # S -> joystick
    0x54,  # T -> quick item
    0x57,  # W -> joystick
    0x70, 0x71, 0x72, 0x73, 0x74,  # F1-F5
}

# Consumed on purpose: modifiers, Delete and special key markers never reach
# the game.  0x00 is the "no key" marker used by PinkPawHeist tools.
INTENTIONALLY_CONSUMED = {
    0x00,
    0x08,
    0x09,
    0x10,
    0x11,
    0x12,
    0x2E,
    0xA0,
    0xA1,
    0xA2,
    0xA3,
    0xA4,
    0xA5,
}

KEY_ACTIONS = {"ClickKey", "LongPressKey", "KeyDown", "KeyUp"}
MOUSE_ACTIONS = {"MouseMove", "RelativeMove", "Scroll"}
TOUCH_NATIVE_ACTIONS = {"Swipe", "LongPress", "TouchDown", "TouchMove", "TouchUp"}


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def strip_jsonc(text: str) -> str:
    """Remove // and /* */ comments outside strings, then trailing commas."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_string = False
    escape = False
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] not in "\r\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    cleaned = "".join(out)
    return re.sub(r",(\s*[}\]])", r"\1", cleaned)


def node_action(node: dict) -> str | None:
    action = node.get("action")
    if isinstance(action, str):
        return action
    if isinstance(action, dict):
        return action.get("type")
    return None


def node_keys(node: dict) -> list[int]:
    values = []
    for candidate in (node.get("key"),):
        values.append(candidate)
    action = node.get("action")
    if isinstance(action, dict):
        param = action.get("param")
        if isinstance(param, dict):
            values.append(param.get("key"))
    keys: list[int] = []
    for value in values:
        if isinstance(value, int):
            keys.append(value)
        elif isinstance(value, list):
            keys.extend(v for v in value if isinstance(v, int))
    return keys


def iter_nodes(data: dict):
    for name, node in data.items():
        if isinstance(node, dict):
            yield name, node


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true", help="fail on unmapped keys")
    args = parser.parse_args()

    action_counts: dict[str, int] = {}
    unmapped: dict[int, list[str]] = {}
    scroll_left: list[str] = []
    mouse_actions: list[str] = []
    native_touch: list[str] = []
    parse_errors: list[str] = []

    for path in sorted(PIPELINE.rglob("*.json")):
        try:
            data = json.loads(strip_jsonc(read(path)))
        except Exception as exc:  # noqa: BLE001 - report and continue
            parse_errors.append(f"{path.relative_to(ROOT)}: {exc}")
            continue
        if not isinstance(data, dict):
            continue

        for name, node in iter_nodes(data):
            action = node_action(node)
            if not action:
                continue
            action_counts[action] = action_counts.get(action, 0) + 1
            location = f"{path.relative_to(ROOT)}::{name}"

            if action == "Scroll":
                scroll_left.append(location)
            if action in MOUSE_ACTIONS and action != "Scroll":
                mouse_actions.append(f"{location} ({action})")
            if action in TOUCH_NATIVE_ACTIONS:
                native_touch.append(f"{location} ({action})")

            if action in KEY_ACTIONS:
                for key in node_keys(node):
                    if key in TOUCH_MAPPED or key in INTENTIONALLY_CONSUMED:
                        continue
                    unmapped.setdefault(key, []).append(location)

    print("== input action counts ==")
    for action, count in sorted(action_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {action:10s} {count}")

    print("\n== native touch actions (no patch needed) ==")
    print(f"  Swipe/LongPress: {len(native_touch)}")

    print("\n== remaining mouse-only actions ==")
    if mouse_actions:
        for item in mouse_actions:
            print(f"  ! {item}")
    else:
        print("  none")

    print("\n== Scroll nodes still using the wheel action ==")
    if scroll_left:
        for item in scroll_left:
            print(f"  ! {item}")
    else:
        print("  none")

    print("\n== ClickKey/LongPressKey/KeyDown/KeyUp keys without a TouchKeyMap entry ==")
    if unmapped:
        for key, locations in sorted(unmapped.items()):
            name = VK_NAMES.get(key, "?")
            print(f"  ! 0x{key:02X} ({name}): {len(locations)} node(s)")
            for location in locations[:4]:
                print(f"      {location}")
            if len(locations) > 4:
                print(f"      ... and {len(locations) - 4} more")
    else:
        print("  none")

    if parse_errors:
        print("\n== JSONC parse errors ==")
        for item in parse_errors:
            print(f"  ! {item}")

    failed = bool(scroll_left or mouse_actions or parse_errors)
    if args.strict and unmapped:
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())