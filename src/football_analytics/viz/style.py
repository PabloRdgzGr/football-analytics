"""Estilo visual común (tema oscuro).

Los tres colores de grupo están validados para fondo oscuro (banda de luminosidad,
croma, contraste y separación para daltonismo); como la separación azul/violeta
está en el límite, los grupos llevan siempre etiqueta y leyenda además del color.
"""
from matplotlib import rcParams

BG = "#0F1420"          # fondo
PANEL = "#161D2E"       # tarjetas
GRID = "#2A3349"        # líneas recesivas
TEXT = "#E8ECF4"        # texto principal
MUTED = "#8C96AB"       # texto secundario
ACCENT = "#C8F04A"      # lima de marca (titulares, no datos)

GROUP_COLORS = {
    "Ataque": "#86AE27",
    "Creación": "#9C78F5",
    "Posesión": "#9C78F5",
    "Defensa": "#1F8CC9",
}

FONT_FAMILY = ["DM Sans", "Inter", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]


def apply() -> None:
    rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "text.color": TEXT,
        "savefig.facecolor": BG,
    })
