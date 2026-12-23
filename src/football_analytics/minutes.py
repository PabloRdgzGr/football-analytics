"""Minutos jugados por jugador a partir de los eventos de un partido.

StatsBomb no da los minutos directamente: se reconstruyen con el once inicial,
las sustituciones, las expulsiones y el último evento del partido.
"""
from __future__ import annotations

from collections import Counter


def _clock(ev: dict) -> float:
    return ev["minute"] + ev["second"] / 60


def _is_red_card(ev: dict) -> bool:
    for key in ("bad_behaviour", "foul_committed"):
        card = ev.get(key, {}).get("card", {}).get("name")
        if card in ("Red Card", "Second Yellow"):
            return True
    return False


def minutes_played(match_events: list[dict]) -> dict[int, dict]:
    """Devuelve {player_id: {name, team, minutes}} para un partido."""
    match_end = max(_clock(ev) for ev in match_events)
    start: dict[int, float] = {}
    end: dict[int, float] = {}
    info: dict[int, dict] = {}

    for ev in match_events:
        etype = ev["type"]["name"]
        if etype == "Starting XI":
            for slot in ev["tactics"]["lineup"]:
                pid = slot["player"]["id"]
                start[pid] = 0.0
                info[pid] = {"name": slot["player"]["name"].replace("''", "'"), "team": ev["team"]["name"]}
        elif etype == "Substitution":
            off = ev["player"]["id"]
            on = ev["substitution"]["replacement"]
            end[off] = _clock(ev)
            start[on["id"]] = _clock(ev)
            info[on["id"]] = {"name": on["name"].replace("''", "'"), "team": ev["team"]["name"]}
        elif _is_red_card(ev) and "player" in ev:
            end[ev["player"]["id"]] = _clock(ev)

    return {
        pid: {**info[pid], "minutes": max(end.get(pid, match_end) - t0, 0.0)}
        for pid, t0 in start.items()
    }


def primary_positions(all_events: list[dict]) -> dict[int, str]:
    """Posición más frecuente de cada jugador en sus eventos."""
    counts: dict[int, Counter] = {}
    for ev in all_events:
        if "player" in ev and "position" in ev:
            counts.setdefault(ev["player"]["id"], Counter())[ev["position"]["name"]] += 1
    return {pid: c.most_common(1)[0][0] for pid, c in counts.items()}
