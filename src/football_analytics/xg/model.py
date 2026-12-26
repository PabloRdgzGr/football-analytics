"""Entrenamiento y evaluación de modelos de xG.

Tres modelos, de menos a más información:
  1. Base: regresión logística con distancia, ángulo y cabezazo.
  2. Logística completa: todas las variables (contexto del tiro + freeze frame).
  3. XGBoost: mismas variables, capaz de capturar interacciones no lineales.

Se compara todo con el xG oficial de StatsBomb sobre los mismos tiros de test.
Los penaltis se excluyen (su xG es prácticamente constante).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

NUMERIC = [
    "distance", "angle", "defenders_in_cone", "defenders_within_3y",
    "nearest_defender_dist", "gk_dist_to_goal", "teammates_in_cone",
]
# Nota: "gk_dist_to_shot" no entra tal cual: es casi distancia − gk_dist_to_goal
# (redundante) y, sin restricciones, hacía que acercarse a portería bajase un poco
# el xG en el simulador. Se usa solo como señal de "portero encima del tirador".
BOOLEAN = [
    "is_header", "first_time", "one_on_one", "open_goal", "follows_dribble",
    "aerial_won", "under_pressure", "gk_in_cone",
]
CATEGORICAL = ["assist_type", "play_pattern", "shot_type", "technique"]
BASE_FEATURES = ["distance", "angle", "is_header"]
GK_TYPICAL_DIST = 3.0   # distancia típica del portero a su portería (mediana real ≈ 3 yardas)

# Restricciones monótonas: conocimiento de fútbol que el modelo debe respetar siempre.
#  -1 = al aumentar la variable el xG nunca sube · +1 = nunca baja · (resto: libre)
# Sin ellas, los árboles aprenden "escalones" raros donde hay pocos datos (p. ej.
# acercarse a portería bajaba el xG). El portero se deja libre a propósito: salir
# puede ayudar (achica) o perjudicar (queda batido), según dónde esté el tiro.
MONOTONE = {
    "distance": -1, "angle": +1,
    "defenders_in_cone": -1, "defenders_within_3y": -1, "nearest_defender_dist": +1,
    "is_header": -1, "under_pressure": -1, "one_on_one": +1, "open_goal": +1,
    "gk_closing_down": -1,
}
# xGOT: cuanto más cerca del palo va el tiro, más difícil de parar
MONOTONE_XGOT = {**MONOTONE, "goal_y_off": +1}

# Solo para el xG a puerta (xGOT): a qué punto de la portería va el balón. La portería
# mide 8 yardas (y de 36 a 44) por 2,67 de alto. goal_y_off = 0 al centro, 4 al palo.
PLACEMENT = ["goal_y_off", "goal_z"]

FEATURE_LABELS_ES = {
    "distance": "Distancia", "angle": "Ángulo de tiro", "defenders_in_cone": "Defensores en el cono",
    "defenders_within_3y": "Defensores a < 3 yardas", "nearest_defender_dist": "Distancia al defensor más cercano",
    "gk_dist_to_goal": "Portero: distancia a portería", "gk_closing_down": "Portero encima del tirador", "gk_missing": "Portero no visible",
    "teammates_in_cone": "Compañeros en el cono", "is_header": "Cabezazo", "first_time": "Al primer toque",
    "one_on_one": "Mano a mano", "open_goal": "Portería vacía", "follows_dribble": "Tras regate",
    "aerial_won": "Duelo aéreo ganado", "under_pressure": "Bajo presión", "gk_in_cone": "Portero en el cono",
    "assist_type": "Tipo de asistencia", "play_pattern": "Tipo de jugada", "shot_type": "Tipo de tiro",
    "technique": "Técnica",
}


def model_shots(shots: pd.DataFrame) -> pd.DataFrame:
    """Tiros aptos para el modelo: sin penaltis y con localización válida."""
    return shots[shots["shot_type"] != "Penalty"].dropna(subset=["x", "y"]).reset_index(drop=True)


def design_matrix(shots: pd.DataFrame, columns: list[str] | None = None, placement: bool = False) -> pd.DataFrame:
    """One-hot de categóricas + numéricas + booleanas. `columns` fija el orden (para predecir).

    `placement` añade dónde va el tiro dentro de la portería (solo para el modelo xGOT).
    """
    X = shots[NUMERIC].astype(float).copy()
    if placement or (columns is not None and "goal_y_off" in columns):
        X["goal_y_off"] = (shots["end_y"].astype(float) - 40).abs().clip(upper=4).fillna(2.0)
        X["goal_z"] = shots["end_z"].astype(float).clip(0, 2.67).fillna(1.0)
    # Portero no visible en el freeze frame (fuera de imagen o portería vacía). Antes
    # se guardaba como distancia 0 y el modelo lo confundía con "portero bajo palos".
    has_ff = shots["has_freeze_frame"] if "has_freeze_frame" in shots else True
    gk_missing = (~pd.Series(has_ff, index=shots.index).astype(bool)) | (shots["gk_dist_to_goal"] <= 0)
    X["gk_missing"] = gk_missing.astype(float)
    X.loc[gk_missing, "gk_dist_to_goal"] = GK_TYPICAL_DIST
    # portero a 3 yardas o menos del tirador: ha salido a achicar
    X["gk_closing_down"] = ((shots["gk_dist_to_shot"] <= 3) & ~gk_missing).astype(float)
    for b in BOOLEAN:
        X[b] = shots[b].fillna(False).astype(float)
    dummies = pd.get_dummies(shots[CATEGORICAL].fillna("none"), prefix=CATEGORICAL, dtype=float)
    X = pd.concat([X, dummies], axis=1)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X


def split_by_match(shots: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Train/test separando partidos completos (evita fugas entre tiros del mismo partido)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(shots, groups=shots["match_id"]))
    return shots.iloc[train_idx].reset_index(drop=True), shots.iloc[test_idx].reset_index(drop=True)


def make_models() -> dict:
    return {
        "Base (distancia + ángulo)": ("base", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
        "Logística completa": ("full", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))),
        "XGBoost": ("full", XGBClassifier(
            n_estimators=500, learning_rate=0.03, max_depth=4, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
            monotone_constraints=MONOTONE,
            # base_score fijo: las versiones antiguas de XGBoost no leen el formato en que
            # las nuevas guardan este valor y usan 0,5 por defecto (inflaba todo el xG).
            # Fijándolo a 0,5 el modelo se interpreta igual en cualquier versión.
            base_score=0.5,
            eval_metric="logloss", n_jobs=4, random_state=42,
        )),
    }


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"log_loss": log_loss(y, p), "brier": brier_score_loss(y, p), "roc_auc": roc_auc_score(y, p)}


@dataclass
class TrainResult:
    models: dict                # nombre -> modelo entrenado
    columns: list[str]          # columnas de la matriz completa
    test: pd.DataFrame          # tiros de test con una columna de predicción por modelo
    metrics: pd.DataFrame       # tabla de métricas (incluye StatsBomb)


def train_and_evaluate(train: pd.DataFrame, test: pd.DataFrame) -> TrainResult:
    X_train_full = design_matrix(train)
    cols = X_train_full.columns.tolist()
    X_test_full = design_matrix(test, cols)
    X = {"base": (train[BASE_FEATURES].astype(float), test[BASE_FEATURES].astype(float)),
         "full": (X_train_full, X_test_full)}
    y_train, y_test = train["is_goal"].astype(int), test["is_goal"].astype(int)

    trained, rows, test = {}, [], test.copy()
    for name, (kind, model) in make_models().items():
        Xtr, Xte = X[kind]
        model.fit(Xtr, y_train)
        test[name] = model.predict_proba(Xte)[:, 1]
        trained[name] = model
        rows.append({"modelo": name, **scores(y_test.to_numpy(), test[name].to_numpy())})
    rows.append({"modelo": "StatsBomb (referencia)", **scores(y_test.to_numpy(), test["xg"].to_numpy())})
    return TrainResult(trained, cols, test, pd.DataFrame(rows))


def fit_final(shots: pd.DataFrame, placement: bool = False) -> tuple[XGBClassifier, list[str]]:
    """XGBoost entrenado con todos los tiros (el que se guarda y se usa después)."""
    X = design_matrix(shots, placement=placement)
    model = make_models()["XGBoost"][1]
    if placement:
        model.set_params(monotone_constraints=MONOTONE_XGOT)
    model.fit(X, shots["is_goal"].astype(int))
    return model, X.columns.tolist()


def out_of_fold_xg(shots: pd.DataFrame, folds: int = 5) -> np.ndarray:
    """xG de cada tiro predicho por un modelo que no lo vio (GroupKFold por partido)."""
    X = design_matrix(shots)
    y = shots["is_goal"].astype(int)
    pred = np.zeros(len(shots))
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups=shots["match_id"]):
        model = make_models()["XGBoost"][1]
        model.fit(X.iloc[tr], y.iloc[tr])
        pred[te] = model.predict_proba(X.iloc[te])[:, 1]
    return pred


def save_xgboost(model: XGBClassifier, columns: list[str], folder: Path,
                 check_rows: pd.DataFrame | None = None) -> None:
    """Guarda el modelo, sus columnas y unos tiros de control con su xG esperado."""
    folder.mkdir(parents=True, exist_ok=True)
    model.save_model(folder / "xg_xgboost.json")
    (folder / "xg_features.json").write_text(json.dumps(columns, indent=2), encoding="utf-8")
    if check_rows is not None:
        X = check_rows[columns]
        check = {"rows": X.values.tolist(),
                 "expected": model.predict_proba(X)[:, 1].tolist()}
        (folder / "xg_check.json").write_text(json.dumps(check), encoding="utf-8")


class ModelCheckError(RuntimeError):
    pass


def load_xgboost(folder: Path) -> tuple[XGBClassifier, list[str]]:
    model = XGBClassifier()
    model.load_model(folder / "xg_xgboost.json")
    columns = json.loads((folder / "xg_features.json").read_text(encoding="utf-8"))
    check_file = folder / "xg_check.json"
    if check_file.exists():  # autocomprobación: ¿predice igual que cuando se entrenó?
        check = json.loads(check_file.read_text(encoding="utf-8"))
        got = model.predict_proba(pd.DataFrame(check["rows"], columns=columns))[:, 1]
        if np.max(np.abs(got - np.array(check["expected"]))) > 0.01:
            import xgboost
            raise ModelCheckError(
                f"El modelo de xG no da los resultados esperados con XGBoost {xgboost.__version__}. "
                "Actualízalo con: pip install -U xgboost   (o reentrena con: python scripts/train_xg.py)"
            )
    return model, columns


def predict_xg(shots: pd.DataFrame, model: XGBClassifier, columns: list[str]) -> np.ndarray:
    """xG propio para cualquier tabla de tiros (los penaltis reciben 0.76, valor medio histórico)."""
    pred = model.predict_proba(design_matrix(shots, columns))[:, 1]
    return np.where(shots["shot_type"] == "Penalty", 0.76, pred)


# ---------------------------------------------------------------------------
# Explicación de una predicción (valores SHAP exactos de XGBoost)
# ---------------------------------------------------------------------------
EXTRA_LABELS = {"gk_missing": "Portero no visible", "gk_closing_down": "Portero encima del tirador"}


def _group_of(col: str) -> str:
    for cat in CATEGORICAL:
        if col.startswith(cat + "_"):
            return cat
    return col


def explain_shot(model: XGBClassifier, X: pd.DataFrame, top: int = 6) -> dict:
    """Descompone el xG de UN tiro en la aportación de cada variable.

    XGBoost da valores SHAP exactos en escala log-odds (pred_contribs). Para
    mostrarlos en "puntos de xG" se suman en orden de importancia sobre la
    sigmoide: cada paso es lo que cambia la probabilidad al añadir esa variable,
    así que las aportaciones suman exactamente xG − xG de un tiro medio.
    """
    import xgboost as xgb
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0]
    bias, values = float(contrib[-1]), contrib[:-1]
    grouped: dict[str, float] = {}
    for col, v in zip(X.columns, values):
        g = _group_of(col)
        grouped[g] = grouped.get(g, 0.0) + float(v)
    order = sorted(grouped.items(), key=lambda kv: -abs(kv[1]))
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    steps, z = [], bias
    shown, rest = order[:top], order[top:]
    for name, v in shown:
        before = sig(z); z += v
        steps.append({"feature": name, "label": FEATURE_LABELS_ES.get(name, EXTRA_LABELS.get(name, name)),
                      "delta": float(sig(z) - before)})
    if rest:
        before = sig(z); z += sum(v for _, v in rest)
        steps.append({"feature": "rest", "label": "Resto de variables", "delta": float(sig(z) - before)})
    return {"base": float(sig(bias)), "xg": float(sig(z)), "steps": steps}
