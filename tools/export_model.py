"""
Exporta el clasificador entrenado (SVM lineal) al firmware.

Lee un modelo de tools/modelos/*.pkl (generado por train_models.py) y escribe:
  components/csi_classifier/include/csi_model_params.h   parámetros para el ESP32-C5 (float32)
  tools/csi_model_params.json                             los mismos valores, para verificar el chip

Comprobaciones antes de exportar (si alguna falla, no se escribe nada):
  - el modelo es una SVM lineal con normalización (Pipeline StandardScaler + LinearSVC)
  - las características son las que calcula el firmware (dyn o full, ventana y salto)
  - la PCA actual (tools/preproc_params.json) se ajustó con las mismas sesiones que el modelo,
    es decir, el modelo espera exactamente la señal que produce el firmware

Uso (modelo de la opción A: SVM lineal dyn entrenada con las 40 sesiones de entrenamiento):
    python tools/export_model.py --modelo tools/modelos/svm_lineal_dyn_w200_tune.pkl \
        --umbral 0 --entrar 3 --salir 5
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from features import FEATURE_SETS, feature_names
from preproc_ref import load_params

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "components" / "csi_classifier" / "include" / "csi_model_params.h"
JSON_OUT = Path(__file__).with_name("csi_model_params.json")
AMP_CODES = {"exact": 0, "approx": 1, "squared": 2}


def load_model(path: Path) -> dict:
    with open(path, "rb") as f:
        saved = pickle.load(f)
    model = saved["modelo"]
    steps = getattr(model, "named_steps", {})
    if "scaler" not in steps or type(steps.get("clf")).__name__ != "LinearSVC":
        raise SystemExit(f"{path.name}: solo se exporta la SVM lineal (Pipeline scaler + LinearSVC)")
    return saved


def check_features(saved: dict) -> tuple[str, int, int, int, int]:
    win = saved["ventana"]
    fs = win["feature_set"]
    if fs not in FEATURE_SETS:
        raise SystemExit(f"conjunto de características desconocido: {fs}")
    n_feat = len(saved["features"])
    n_ch = n_feat // len(FEATURE_SETS[fs])
    if saved["features"] != feature_names(n_ch, fs):
        raise SystemExit("el orden de las características del modelo no coincide con features.py")
    return fs, n_ch, win["length"], win["hop"], win["max_missing"]


def check_preproc(saved: dict, params: dict, n_ch: int) -> None:
    """El modelo debe haberse entrenado con la misma PCA que lleva el firmware."""
    pp = saved["preproc"]
    if not pp["pca"] or n_ch != params["pca_components"]:
        raise SystemExit("el modelo no se entrenó sobre la salida de la PCA del firmware")
    model_sessions = {s + ".csv" for s in saved["sesiones_entrenamiento"]}
    pca_sessions = set(params["sources"])
    if model_sessions != pca_sessions:
        only_m, only_p = sorted(model_sessions - pca_sessions), sorted(pca_sessions - model_sessions)
        raise SystemExit("la PCA actual y el modelo se ajustaron con sesiones distintas; regenera la PCA "
                         f"(gen_preproc_params.py --excluir ...) o el modelo.\n  solo modelo: {only_m}\n"
                         f"  solo PCA: {only_p}")


def c_float(v: float) -> str:
    """Literal float de C válido: 0 -> 0.0f, 3 -> 3.0f, 1e-05 -> 1e-05f."""
    s = f"{float(v):.9g}"
    return (s if any(c in s for c in ".en") else s + ".0") + "f"


def c_floats(name: str, values: np.ndarray, per_line: int = 4) -> str:
    items = [c_float(v) for v in values]
    rows = [", ".join(items[i:i + per_line]) for i in range(0, len(items), per_line)]
    return f"static const float {name}[CSI_CLF_N_FEATURES] = {{\n    " + ",\n    ".join(rows) + "\n};\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="tools/modelos/svm_lineal_dyn_w200_tune.pkl")
    ap.add_argument("--umbral", type=float, default=0.0, help="puntuación > umbral -> ocupado")
    ap.add_argument("--entrar", type=float, default=3.0, help="segundos seguidos de 'ocupado' para pasar a ocupado")
    ap.add_argument("--salir", type=float, default=5.0, help="segundos seguidos de 'vacío' para volver a vacío")
    args = ap.parse_args()

    path = Path(args.modelo)
    saved = load_model(path)
    params = load_params()
    fs, n_ch, win, hop, max_missing = check_features(saved)
    check_preproc(saved, params, n_ch)

    scaler, svm = saved["modelo"].named_steps["scaler"], saved["modelo"].named_steps["clf"]
    mean = scaler.mean_.astype(np.float32)
    inv_scale = (1.0 / scaler.scale_).astype(np.float32)
    weight = svm.coef_.ravel().astype(np.float32)
    bias = np.float32(svm.intercept_[0])
    hop_s = hop / params["fs"]
    enter = max(1, round(args.entrar / hop_s))
    leave = max(1, round(args.salir / hop_s))
    pp = saved["preproc"]
    kinds = {name: i for i, name in enumerate(FEATURE_SETS[fs])}

    header = f"""/* Generado por tools/export_model.py -- no editar a mano. */
/* Modelo: {path.name} ({saved['nombre']}, características {fs}, C = {svm.C:g}) */
/* Entrenado con {len(saved['sesiones_entrenamiento'])} sesiones; exactitud balanceada en validación {saved['validacion_bal']:.3f}"""
    if saved.get("test_bal") is not None:
        header += f", test {saved['test_bal']:.3f}"
    header += f""" */
#pragma once

/* Señal de entrada: salida del preprocesamiento con esta configuración (se comprueba al compilar) */
#define CSI_CLF_PP_HAMPEL_W         {pp['w']}
#define CSI_CLF_PP_HAMPEL_BETA_X10  {pp['beta_x10']}
#define CSI_CLF_PP_AMP_VARIANT      {AMP_CODES[pp['amp']]}
#define CSI_CLF_PP_USE_TOPK         {int(pp['chanset'] == 'top')}
#define CSI_CLF_PP_USE_PCA          {int(pp['pca'])}

#define CSI_CLF_N_CHANNELS          {n_ch}
#define CSI_CLF_WINDOW              {win}     /* muestras por ventana ({win / params['fs']:g} s) */
#define CSI_CLF_HOP                 {hop}      /* una decisión cada {hop_s:g} s */
#define CSI_CLF_MAX_MISSING         {max_missing}       /* tramas perdidas toleradas por ventana */

/* Características: bloques de N_CHANNELS valores, en este orden (-1 = no se usa) */
#define CSI_CLF_FEAT_MEAN           {kinds.get('mean', -1)}
#define CSI_CLF_FEAT_STD            {kinds.get('std', -1)}
#define CSI_CLF_FEAT_RANGE          {kinds.get('range', -1)}
#define CSI_CLF_FEAT_MAD            {kinds.get('mad', -1)}
#define CSI_CLF_N_FEATURES          {len(saved['features'])}

/* Decisión: puntuación = bias + sum(weight * (x - mean) * inv_scale); ocupado si > umbral */
#define CSI_CLF_THRESHOLD           {c_float(np.float32(args.umbral))}
#define CSI_CLF_ENTER_DECISIONS     {enter}      /* {enter * hop_s:g} s seguidos de 'ocupado' -> OCUPADO */
#define CSI_CLF_EXIT_DECISIONS      {leave}     /* {leave * hop_s:g} s seguidos de 'vacío' -> VACÍO */

/* Las tablas solo se definen en csi_classifier.c */
#ifdef CSI_CLF_DEFINE_TABLES

static const float csi_clf_bias = {c_float(bias)};

{c_floats('csi_clf_mean', mean)}
{c_floats('csi_clf_inv_scale', inv_scale)}
{c_floats('csi_clf_weight', weight)}
#endif /* CSI_CLF_DEFINE_TABLES */
"""
    HEADER.parent.mkdir(parents=True, exist_ok=True)
    HEADER.write_text(header, encoding="utf-8")

    JSON_OUT.write_text(json.dumps({
        "modelo": path.name, "feature_set": fs, "n_channels": n_ch, "window": win, "hop": hop,
        "max_missing": max_missing, "threshold": float(np.float32(args.umbral)), "enter": enter, "exit": leave,
        "bias": float(bias), "mean": mean.tolist(), "inv_scale": inv_scale.tolist(), "weight": weight.tolist(),
        "features": saved["features"],
    }, indent=1))

    # Comprobación: la fórmula del firmware reproduce la decisión de scikit-learn
    rng = np.random.default_rng(0)
    x = scaler.mean_ + rng.normal(size=(1000, len(mean))) * scaler.scale_ * 2
    ours = bias + ((x.astype(np.float32) - mean) * inv_scale) @ weight
    ref = saved["modelo"].decision_function(x)
    print(f"modelo {path.name}: {fs}, {len(mean)} características, C = {svm.C:g}, "
          f"entrenado con {len(saved['sesiones_entrenamiento'])} sesiones")
    print(f"decisión: umbral {args.umbral:g}, entrar tras {enter} decisiones ({enter * hop_s:g} s), "
          f"salir tras {leave} ({leave * hop_s:g} s)")
    print(f"fórmula del firmware vs scikit-learn: error max {np.abs(ours - ref).max():.2e}")
    print(f"escrito {HEADER.relative_to(ROOT)} y {JSON_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
