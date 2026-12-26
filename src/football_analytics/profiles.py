"""Perfil por posición: qué se mira de cada jugador según su rol.

La pestaña Jugadores se divide en cuatro roles. Cada rol tiene tarjetas temáticas
("Duelos", "Bajo presión", "Finalización"...) con métricas en contexto: por 90,
ajustadas por posesión en lo defensivo, con su percentil frente a su posición y la
media de su grupo. Las métricas de estilo (altura defensiva, % de presión en campo
rival) no son "mejores" o "peores": describen cómo juega y se muestran en gris.
"""
from __future__ import annotations

ROLES = {
    "delantero": {
        "label": "Delantero",
        "groups": ["Delanteros", "Extremos", "Mediapuntas"],
        "description": "Finalización, calidad del tiro, presencia en el área, creación y presión alta.",
    },
    "medio": {
        "label": "Medio",
        "groups": ["Centrocampistas"],
        "description": "Progresión, juego bajo presión, pérdidas, creación y trabajo sin balón.",
    },
    "defensa": {
        "label": "Defensa",
        "groups": ["Centrales", "Laterales"],
        "description": "Duelos, intercepciones, recuperación tras pérdida, presión y altura de la línea.",
    },
    "portero": {
        "label": "Portero",
        "groups": ["Porteros"],
        "description": "Goles evitados con xGOT, paradas, salidas y juego con el pie.",
    },
}
ROLE_OF_GROUP = {g: role for role, r in ROLES.items() for g in r["groups"]}

# Métricas de estilo: el percentil dice "más que el X %", sin juicio de valor.
STYLE = {"def_height", "opp_half_pressure_share", "counterpress_share"}

# Detalle "a/b" que se enseña debajo de un porcentaje (numerador, denominador)
DETAIL = {
    "pass_pct": ("passes_completed", "passes_attempted"),
    "pass_pct_up": ("passes_completed_up", "passes_attempted_up"),
    "pass_pct_calm": ("passes_completed_calm", "passes_attempted_calm"),
    "pressure_regain_pct": ("pressure_regains", "pressures"),
    "ground_duel_pct": ("tackles_won", "ground_duels"),
    "aerial_pct": ("aerials_won", "aerials_total"),
    "sot_pct": ("np_sot", "np_shots"),
    "dribble_pct": ("dribbles", "dribbles_attempted"),
    "save_pct": ("saves", "sot_faced"),
}

# Tarjetas por rol: (título, pregunta que responde, [métricas]). Una tarjeta puede
# depender del grupo concreto (central y lateral tienen balón distinto).
CARDS = {
    "delantero": [
        ("Finalización", "¿Marca lo que sus ocasiones merecen?",
         ["goals_p90", "npxg_p90", "goals_minus_xg_p90", "shots_p90"]),
        ("Calidad del tiro", "¿Elige buenos tiros y los coloca bien?",
         ["xg_per_shot", "sot_pct", "shot_placement_p90"]),
        ("Presencia en el área", "¿Vive donde se marcan los goles?",
         ["box_touches_p90", "box_receptions_p90"]),
        ("Creación y regate", "¿Genera para los demás y desborda?",
         ["key_passes_p90", "xa_p90", "dribbles_p90", "dribble_pct", "progressive_carries_p90"]),
        ("Presión alta", "¿Defiende desde arriba?",
         ["high_pressures_padj_p90", "counterpressures_p90", "pressure_regains_p90", "pressure_regain_pct"]),
    ],
    "medio": [
        ("Progresión", "¿Hace avanzar al equipo?",
         ["progressive_passes_p90", "progressive_carries_p90", "final_third_passes_p90", "long_passes_p90"]),
        ("Bajo presión", "¿Mantiene la precisión cuando le aprietan?",
         ["pass_pct_up", "pass_pct_calm", "turnovers_p90", "turnovers_own_half_p90"]),
        ("Creación", "¿Llega al último pase?",
         ["key_passes_p90", "xa_p90", "box_passes_p90", "dribbles_p90", "dribble_pct"]),
        ("Sin balón", "¿Corta y recupera?",
         ["recoveries_padj_p90", "interceptions_padj_p90", "tackles_won_padj_p90", "ground_duel_pct"]),
        ("Presión y tras pérdida", "¿Presiona con éxito y reacciona al perderla?",
         ["pressures_padj_p90", "pressure_regain_pct", "counterpress_recoveries_p90", "counterpressures_p90"]),
    ],
    "defensa": [
        ("Duelos", "¿Gana los duelos o le superan?",
         ["aerials_won_p90", "aerial_pct", "tackles_won_padj_p90", "ground_duel_pct", "dribbled_past_p90"]),
        ("Lectura del juego", "¿Anticipa y protege el área?",
         ["interceptions_padj_p90", "blocks_padj_p90", "clearances_padj_p90", "errors_p90"]),
        ("Recuperación tras pérdida", "¿Reacciona en los 5 segundos después de perderla?",
         ["counterpress_recoveries_p90", "counterpressures_p90", "recoveries_padj_p90"]),
        ("Presión", "¿Cuánto presiona y cuántas veces recupera?",
         ["pressures_padj_p90", "pressure_regain_pct", "pressure_regains_p90", "opp_half_pressure_share"]),
        ("Altura defensiva", "¿Defiende adelantado o hundido?", ["def_height"]),
        {"Centrales": ("Salida de balón", "¿Inicia el juego con seguridad?",
                       ["pass_pct", "pass_pct_up", "progressive_passes_p90", "long_passes_p90"]),
         "Laterales": ("Aporte ofensivo", "¿Suma en ataque por su banda?",
                       ["crosses_p90", "box_passes_p90", "xa_p90", "progressive_carries_p90"])},
    ],
    "portero": [
        ("Paradas", "¿Evita más goles de los que debería encajar?",
         ["goals_prevented_p90", "save_pct", "saves_p90"]),
        ("Salidas", "¿Domina el área y sale fuera de ella?", ["gk_claims_p90", "gk_sweeper_p90"]),
        ("Juego con el pie", "¿Participa en la salida de balón?",
         ["pass_pct", "pass_pct_up", "long_passes_p90", "progressive_passes_p90"]),
    ],
}


def role_of(position_group: str) -> str:
    return ROLE_OF_GROUP.get(position_group, "delantero")


def cards_for(position_group: str) -> list[tuple[str, str, list[str]]]:
    out = []
    for card in CARDS[role_of(position_group)]:
        if isinstance(card, dict):
            card = card.get(position_group)
            if card is None:
                continue
        out.append(card)
    return out
