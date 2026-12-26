"""Entrena y evalúa el modelo de xG propio y genera sus gráficos.

Uso:
    python scripts/train_xg.py

Requiere haber procesado antes las ligas con scripts/build_dataset.py.
Salidas:
    models/xg_xgboost.json, models/xg_features.json   modelo listo para usar
    reports/xg/metrics.csv, reports/xg/finishers.csv  métricas y rematadores
    docs/img/xg_*.png                                  gráficos para el README
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from football_analytics.goalkeepers import on_target_shots  # noqa: E402
from football_analytics.xg.model import (  # noqa: E402
    design_matrix, fit_final, model_shots, out_of_fold_xg, save_xgboost, scores, split_by_match, train_and_evaluate,
)
from football_analytics.xg.plots import (  # noqa: E402
    plot_calibration, plot_feature_importance, plot_xg_map, plot_defence_effect,
)


def main() -> None:
    files = sorted((ROOT / "data" / "processed").glob("*/shots.parquet"))
    if not files:
        sys.exit("No hay datos procesados. Ejecuta antes scripts/build_dataset.py --comp all")
    everything = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    # se entrena solo con las ligas 15/16; los torneos (si están) quedan para evaluar
    is_league = everything["competition"].str.endswith("15/16")
    all_shots, tournaments = everything[is_league].reset_index(drop=True), everything[~is_league]
    shots = model_shots(all_shots)
    print(f"{len(shots):,} tiros sin penalti · {shots['is_goal'].mean():.1%} acaban en gol")

    # 1) Split aleatorio por partidos (80/20)
    train, test = split_by_match(shots)
    res = train_and_evaluate(train, test)
    print("\nTest aleatorio (20 % de los partidos):")
    print(res.metrics.round(4).to_string(index=False))

    # 2) Generalización: entrenar con 3 ligas y evaluar en la cuarta
    holdout = "LaLiga 15/16"
    res_league = train_and_evaluate(shots[shots["competition"] != holdout],
                                    shots[shots["competition"] == holdout])
    print(f"\nEntrenado sin {holdout}, evaluado en {holdout}:")
    print(res_league.metrics.round(4).to_string(index=False))

    evals = [res.metrics.assign(evaluacion="20 % partidos"),
             res_league.metrics.assign(evaluacion=f"liga no vista: {holdout}")]
    # Generalización extrema: selecciones nacionales y otra época (Euro 2024, Mundial 2022)
    if len(tournaments):
        res_t = train_and_evaluate(shots, model_shots(tournaments.reset_index(drop=True)))
        names = " + ".join(sorted(tournaments["competition"].unique()))
        print(f"\nEntrenado con las 4 ligas 15/16, evaluado en {names} ({len(model_shots(tournaments))} tiros):")
        print(res_t.metrics.round(4).to_string(index=False))
        evals.append(res_t.metrics.assign(evaluacion=f"torneos no vistos: {names}"))
    out = ROOT / "reports" / "xg"
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(evals).to_csv(out / "metrics.csv", index=False)

    # 3) Modelo final con todos los tiros
    xgb, columns = fit_final(shots)
    check_rows = design_matrix(shots.sample(20, random_state=0), columns)
    save_xgboost(xgb, columns, ROOT / "models", check_rows)
    print("\n✓ modelo guardado en models/")

    # 3b) Modelo de xG a puerta (porteros): solo tiros entre los tres palos
    ot = on_target_shots(all_shots)
    tr_ot, te_ot = split_by_match(ot)
    xgot_eval, xgot_cols = fit_final(tr_ot, placement=True)       # con la colocación del tiro
    xgot_noplace, noplace_cols = fit_final(tr_ot)
    p_np = xgot_noplace.predict_proba(design_matrix(te_ot, noplace_cols))[:, 1]
    p_ot = xgot_eval.predict_proba(design_matrix(te_ot, xgot_cols))[:, 1]
    base_rate = tr_ot["is_goal"].mean()
    print(f"\nxG a puerta ({len(ot):,} tiros a puerta, {ot['is_goal'].mean():.0%} gol): "
          f"log loss {scores(te_ot['is_goal'].to_numpy(), p_ot)['log_loss']:.4f} "
          f"vs. {scores(te_ot['is_goal'].to_numpy(), p_np)['log_loss']:.4f} sin la colocación "
          f"y {scores(te_ot['is_goal'].to_numpy(), np.full(len(te_ot), base_rate))['log_loss']:.4f} sin modelo")
    xgot, xgot_cols = fit_final(ot, placement=True)
    save_xgboost(xgot, xgot_cols, ROOT / "models" / "xgot", design_matrix(ot.sample(20, random_state=0), xgot_cols))
    print("✓ modelo de xG a puerta guardado en models/xgot/")

    # 4) Rematadores: goles reales frente a nuestro xG.
    #    Predicciones fuera de muestra (5 folds por partido): cada tiro lo valora
    #    un modelo que no lo vio al entrenar, si no la comparación estaría sesgada.
    np_shots = shots.copy()
    np_shots["xg_model"] = out_of_fold_xg(shots)
    fin = (np_shots.groupby(["player_id", "player", "team", "competition"])
           .agg(tiros=("is_goal", "size"), goles=("is_goal", "sum"),
                xg_modelo=("xg_model", "sum"), xg_statsbomb=("xg", "sum"))
           .reset_index())
    fin = fin[fin["tiros"] >= 40]
    fin["goles_menos_xg"] = fin["goles"] - fin["xg_modelo"]
    fin = fin.sort_values("goles_menos_xg", ascending=False).round(2)
    fin.drop(columns="player_id").to_csv(out / "finishers.csv", index=False)
    print("\nMejores definidores (goles − xG propio, mínimo 40 tiros):")
    print(fin[["player", "team", "tiros", "goles", "xg_modelo", "goles_menos_xg"]].head(8).to_string(index=False))

    # 5) Gráficos
    img = ROOT / "docs" / "img"
    img.mkdir(parents=True, exist_ok=True)
    plot_calibration(res.test, ["XGBoost", "Logística completa"], img / "xg_calibracion.png")
    plot_feature_importance(xgb, columns, img / "xg_importancia.png")
    plot_xg_map(xgb, columns, shots, img / "xg_mapa.png")
    plot_defence_effect(xgb, columns, shots, img / "xg_efecto_defensa.png")
    print("✓ gráficos en docs/img/")


if __name__ == "__main__":
    main()
