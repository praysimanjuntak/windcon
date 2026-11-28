#!/usr/bin/env python3
"""Compose fit_spiral.py override files into one: later files win, then --set pairs.

    compose_overrides.py <out.json|-> <overrides.json>... [--set z_begin=2500 z_end=3500 optimizer_random_seed=1]

A --set value is read as JSON when it parses (2500, 36.0, true), else kept as a string. The output ('-': standard
output) has its keys sorted, one per line, as the run configs of the results were written. Where the files of configs/
overlap, the later one wins: the rays files (rays_pair36.json, rays_w36.json) share four keys with the stage files
(team_fit_Va.json, team_fit_Vb.json) and set them for the rays: dense_spacing_mode winding_model, input_use_outer_shell
true, input_use_winding_inference true, loss_weight_dense_spacing 36; team_count_PHerc0332.json also sets
input_use_outer_shell true; scroll_PHerc0332.json shares no key with them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def parse_settings(pairs: list[str]) -> dict:
    settings = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set takes key=value, not {pair!r}")
        settings[key] = parse_value(value)
    return settings


def compose(parts: list[dict], settings: dict | None = None) -> dict:
    """The parts merged left to right, then the settings."""
    result: dict = {}
    for part in parts:
        result.update(part)
    result.update(settings or {})
    return dict(sorted(result.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", help="file to write, or - for standard output")
    ap.add_argument("parts", type=Path, nargs="+")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    composed = compose([json.loads(p.read_text()) for p in args.parts], parse_settings(args.set))
    text = json.dumps(composed, indent=1) + "\n"
    if args.out == "-":
        print(text, end="")
        return
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)


if __name__ == "__main__":
    main()
