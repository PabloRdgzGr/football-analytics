"""Estilo visual común de los informes (PDF/PNG) y gráficos: la identidad de la web en papel.

Fondo claro (pensado para imprimir), tinta casi negra y el color reservado para los datos:
- categorías del radar: naranja (ataque), violeta (creación), turquesa (defensa), validadas
  para daltonismo (separación ΔE ≥ 12 entre todas las parejas) y siempre con etiqueta;
- realce en gráficos: azul; segunda serie: naranja;
- percentiles: divergente azul (por encima) ↔ rojo (por debajo), gris en la media.
Tipografía Barlow (texto) y Barlow Condensed (titulares y cifras), incluidas en el proyecto
(licencia OFL) para que el informe salga igual en cualquier ordenador.
"""
from pathlib import Path

from matplotlib import font_manager, rcParams
from matplotlib.colors import LinearSegmentedColormap

BG = "#FFFFFF"          # página
PANEL = "#F6F5F2"       # tarjetas
GRID = "#E2DFD8"        # líneas finas
TEXT = "#17181A"        # tinta
MUTED = "#6B6A66"       # tinta secundaria
ACCENT = TEXT           # énfasis de texto (titulares, etiquetas): tinta, sin color de marca
VIZ = "#257DE0"         # realce en gráficos (goles, pases progresivos, su altura...)
VIZ_2 = "#F47230"       # segunda serie
BAD = "#E0484A"         # goles encajados, por debajo

GROUP_COLORS = {
    "Ataque": "#F47230",
    "Creación": "#6A4CE2",
    "Posesión": "#6A4CE2",
    "Defensa": "#00B894",
}
PCT_ELITE, PCT_ABOVE, PCT_AVG, PCT_BELOW, PCT_STYLE = "#1B64BE", "#6AABF1", "#C9C5BD", "#E0484A", "#A8A49C"
HEAT = LinearSegmentedColormap.from_list("heat", ["#E3EEFC", "#9DC8F7", "#519CED", "#2370CD", "#0E3D7E"])

FONTS = Path(__file__).parent / "fonts"
DISPLAY = ["Barlow Condensed", "DejaVu Sans"]   # lista: matplotlib busca cada símbolo en orden
# DejaVu Sans va justo detrás: matplotlib la usa para los símbolos que Barlow no tiene (↓, ▲, ≥)
FONT_FAMILY = ["Barlow", "DejaVu Sans"]


def _register_fonts() -> None:
    for ttf in FONTS.glob("*.ttf"):
        try:
            font_manager.fontManager.addfont(str(ttf))
        except (OSError, RuntimeError):      # fuente dañada o ilegible: se usa la del sistema
            pass


def apply() -> None:
    _register_fonts()
    rcParams.update({
        "font.family": FONT_FAMILY,           # como lista para que funcione el respaldo por símbolo
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "text.color": TEXT,
        "savefig.facecolor": BG,
    })
