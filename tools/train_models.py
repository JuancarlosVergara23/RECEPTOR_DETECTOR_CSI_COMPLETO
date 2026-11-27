"""
Entrena y compara SVM lineal, Random Forest y KNN para detectar presencia (vacío / ocupado).

Dos niveles de evaluación:
  1. Validación por sesión (leave-one-session-out) sobre las sesiones de ENTRENAMIENTO: en cada
     pliegue se deja fuera una sesión completa, se entrena con las demás y se predice la que el
     modelo nunca vio. Sirve para comparar modelos y elegir hiperparámetros.
  2. Test final (--test): sesiones apartadas desde el principio. No se usan ni para la PCA
     (ver gen_preproc_params.py --excluir) ni para la validación ni para entrenar el modelo final;
     solo se predicen una vez al final. Es el número "honesto" para el informe.

Métricas: exactitud, exactitud balanceada, F1 de "ocupado", matriz de confusión, exactitud por
sesión y las mismas tras suavizar (voto mayoritario de las últimas N ventanas, como en el chip).
Coste en el ESP32-C5 (estimado): memoria del modelo y operaciones por decisión.

Guarda cada modelo final (entrenado con todas las sesiones de entrenamiento) en
tools/modelos/<modelo>_<tag>.pkl, para export_model.py.

Uso:
    python tools/train_models.py --registro datos/registro_sesiones.csv \
        --test ocupado_s07 ocupado_s08 vacio_s10 vacio_s20
    python tools/train_models.py ... --features dyn      # sin la media (más robusto a deriva)
    python tools/train_models.py ... --tune --plot      # hiperparámetros por validación anidada
"""
from __future__ import annotations

import argparse
import csv
import pickle
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from features import FEATURE_SETS, PREPROC_CFG, Dataset, WindowConfig, build_dataset, check_balance
from preproc_ref import CLASSES

OUT_DIR = Path(__file__).with_name("resultados")
MODEL_DIR = Path(__file__).with_name("modelos")
FLOAT_BYTES = 4
INNER_FOLDS = 5                 # validación interna para --tune (por grupos de sesiones)


# ---------------------------------------------------------------- modelos

def make_models() -> dict[str, tuple[object, dict]]:
    """Modelo base + rejilla de hiperparámetros (solo con --tune)."""
    return {
        "svm_lineal": (
            Pipeline([("scaler", StandardScaler()),
                      ("clf", LinearSVC(C=1.0, class_weight="balanced", max_iter=20000))]),
            {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "random_forest": (
            # Sin escalado: los árboles no lo necesitan (y en C se ahorra el paso)
            RandomForestClassifier(n_estimators=30, max_depth=8, min_samples_leaf=5,
                                   class_weight="balanced", random_state=0, n_jobs=-1),
            {"n_estimators": [10, 30, 60], "max_depth": [4, 8, 12]},
        ),
        "knn": (
            Pipeline([("scaler", StandardScaler()),
                      ("clf", KNeighborsClassifier(n_neighbors=5))]),
            {"clf__n_neighbors": [3, 5, 11, 21]},
        ),
    }


def chip_cost(name: str, model, n_features: int) -> tuple[int, int, str]:
    """(bytes del modelo en flash, operaciones por decisión, descripción) para el ESP32-C5."""
    F = n_features
    if name == "svm_lineal":
        # media y escala del StandardScaler + pesos + sesgo (float32)
        return (3 * F + 1) * FLOAT_BYTES, 3 * F, "escalado + producto escalar"
    if name == "random_forest":
        trees = model.estimators_
        nodes = sum(t.tree_.node_count for t in trees)
        depth = sum(t.tree_.max_depth for t in trees)
        # por nodo: umbral float32 + índice de característica int16 + hijos int16 x2
        return nodes * (FLOAT_BYTES + 2 + 2 + 2), depth, f"{len(trees)} árboles, {nodes} nodos"
    if name == "knn":
        clf = model.named_steps["clf"]
        n = clf.n_samples_fit_
        return (n * F + 2 * F) * FLOAT_BYTES + n, n * F, f"{n} ventanas guardadas, k={clf.n_neighbors}"
    raise ValueError(name)


# ---------------------------------------------------------------- evaluación

def smooth_votes(pred: np.ndarray, n: int) -> np.ndarray:
    """Voto mayoritario causal de las últimas n decisiones (lo que hará el chip)."""
    if n <= 1:
        return pred
    c = np.cumsum(np.r_[0, pred])
    idx = np.arange(1, len(pred) + 1)
    lo = np.maximum(idx - n, 0)
    votes = c[idx] - c[lo]
    return (2 * votes > (idx - lo)).astype(int)


def smooth_by_session(pred: np.ndarray, groups: np.ndarray, n: int) -> np.ndarray:
    out = np.empty_like(pred)
    for g in np.unique(groups):
        m = groups == g                     # las ventanas de cada sesión están en orden temporal
        out[m] = smooth_votes(pred[m], n)
    return out


def fit_one(base, grid: dict, X, y, groups, tune: bool):
    n_groups = len(np.unique(groups))
    if not tune or n_groups < 3:
        return clone(base).fit(X, y), None
    cv = GroupKFold(n_splits=min(INNER_FOLDS, n_groups))
    gs = GridSearchCV(clone(base), grid, cv=cv, scoring="balanced_accuracy", n_jobs=-1)
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_, gs.best_params_


def metrics(ds: Dataset, pred: np.ndarray, smooth: int) -> dict:
    pred_s = smooth_by_session(pred, ds.groups, smooth)
    per_session = {}
    for s in ds.sessions:
        m = ds.groups == s["sesion"]
        per_session[s["sesion"]] = (accuracy_score(ds.y[m], pred[m]), accuracy_score(ds.y[m], pred_s[m]))
    return {
        "exactitud": accuracy_score(ds.y, pred),
        "exactitud_bal": balanced_accuracy_score(ds.y, pred),
        "f1_ocupado": f1_score(ds.y, pred, pos_label=1, zero_division=0),
        "exactitud_suav": accuracy_score(ds.y, pred_s),
        "exactitud_bal_suav": balanced_accuracy_score(ds.y, pred_s),
        "peor_sesion": min(v[0] for v in per_session.values()),
        "cm": confusion_matrix(ds.y, pred, labels=[0, 1]),
        "por_sesion": per_session,
        "pred": pred,
    }


def evaluate(train: Dataset, test: Dataset | None, name: str, base, grid: dict,
             tune: bool, smooth: int) -> dict:
    pred = np.empty_like(train.y)
    for tr, te in LeaveOneGroupOut().split(train.X, train.y, train.groups):
        model, _ = fit_one(base, grid, train.X[tr], train.y[tr], train.groups[tr], tune)
        pred[te] = model.predict(train.X[te])

    final, best = fit_one(base, grid, train.X, train.y, train.groups, tune)
    mem, ops, desc = chip_cost(name, final, train.X.shape[1])
    r = {"modelo": name, "cv": metrics(train, pred, smooth), "test": None,
         "bytes_chip": mem, "ops_decision": ops, "detalle_chip": desc,
         "hiperparametros": best, "final": final}
    if test is not None:
        r["test"] = metrics(test, final.predict(test.X), smooth)
    return r


# ---------------------------------------------------------------- informe

def print_table(results: list[dict], key: str, smooth: int, title: str) -> None:
    print(f"\n=== {title} ===")
    hdr = (f"{'modelo':14s} {'exact.':>7s} {'bal.':>7s} {'F1 ocup':>8s} {'bal.suav' + str(smooth):>10s} "
           f"{'peor ses.':>9s} {'memoria':>10s} {'ops/dec':>8s}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        m = r[key]
        print(f"{r['modelo']:14s} {m['exactitud']:7.3f} {m['exactitud_bal']:7.3f} {m['f1_ocupado']:8.3f} "
              f"{m['exactitud_bal_suav']:10.3f} {m['peor_sesion']:9.3f} {r['bytes_chip'] / 1024:7.1f} KB "
              f"{r['ops_decision']:8d}")


def print_sessions(ds: Dataset, results: list[dict], key: str, title: str) -> None:
    print(f"\n=== {title} (sin suavizar / suavizada) ===")
    names = [r["modelo"] for r in results]
    print(f"{'sesion':20s} {'clase':8s} " + " ".join(f"{n:>15s}" for n in names))
    for s in ds.sessions:
        cells = [f"{r[key]['por_sesion'][s['sesion']][0]:.3f} / {r[key]['por_sesion'][s['sesion']][1]:.3f}"
                 for r in results]
        print(f"{s['sesion']:20s} {s['clase']:8s} " + " ".join(f"{c:>15s}" for c in cells))


def print_report(train: Dataset, test: Dataset | None, results: list[dict], smooth: int) -> None:
    print_table(results, "cv", smooth, "Validación por sesión (sesiones de entrenamiento)")
    print_sessions(train, results, "cv", "Exactitud por sesión en la validación")
    if test is not None:
        print_table(results, "test", smooth, "TEST FINAL (sesiones apartadas)")
        print_sessions(test, results, "test", "Exactitud por sesión de test")

    print("\n=== Matrices de confusión (filas = real vacio/ocupado, columnas = predicho) ===")
    for r in results:
        line = f"{r['modelo']:14s} validación {r['cv']['cm'].tolist()}"
        if r["test"]:
            line += f" | test {r['test']['cm'].tolist()}"
        print(line)
        extra = f"  coste chip: {r['detalle_chip']}"
        if r["hiperparametros"]:
            extra += f" | hiperparámetros: {r['hiperparametros']}"
        print(extra)


def save_results(train: Dataset, test: Dataset | None, results: list[dict], tag: str) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / f"comparativa_{tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["modelo", "conjunto", "exactitud", "exactitud_balanceada", "f1_ocupado",
                    "exactitud_bal_suavizada", "peor_sesion", "memoria_bytes", "ops_por_decision",
                    "detalle", "hiperparametros"])
        for r in results:
            for key in ("cv", "test"):
                m = r[key]
                if m is None:
                    continue
                w.writerow([r["modelo"], "validacion" if key == "cv" else "test",
                            f"{m['exactitud']:.4f}", f"{m['exactitud_bal']:.4f}", f"{m['f1_ocupado']:.4f}",
                            f"{m['exactitud_bal_suav']:.4f}", f"{m['peor_sesion']:.4f}", r["bytes_chip"],
                            r["ops_decision"], r["detalle_chip"], r["hiperparametros"] or ""])
    with open(OUT_DIR / f"por_sesion_{tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["sesion", "clase", "conjunto", "ventanas"] + [r["modelo"] for r in results])
        for ds, key in ((train, "cv"), (test, "test")):
            if ds is None:
                continue
            for s in ds.sessions:
                w.writerow([s["sesion"], s["clase"], "validacion" if key == "cv" else "test", s["ventanas"]]
                           + [f"{r[key]['por_sesion'][s['sesion']][0]:.4f}" for r in results])

    MODEL_DIR.mkdir(exist_ok=True)
    for r in results:
        with open(MODEL_DIR / f"{r['modelo']}_{tag}.pkl", "wb") as f:
            pickle.dump({"modelo": r["final"], "nombre": r["modelo"], "features": train.names,
                         "ventana": asdict(train.wcfg), "preproc": asdict(PREPROC_CFG),
                         "sesiones_entrenamiento": [s["sesion"] for s in train.sessions],
                         "sesiones_test": [s["sesion"] for s in test.sessions] if test else [],
                         "validacion_bal": r["cv"]["exactitud_bal"],
                         "test_bal": r["test"]["exactitud_bal"] if r["test"] else None}, f)
    print(f"\nResultados en {OUT_DIR}\\*_{tag}.csv | modelos en {MODEL_DIR}\\*_{tag}.pkl")


def plot_results(train: Dataset, test: Dataset | None, results: list[dict], tag: str) -> None:
    import matplotlib
    matplotlib.use("Agg")               # solo guarda archivos, no abre ventanas
    import matplotlib.pyplot as plt

    OUT_DIR.mkdir(exist_ok=True)
    keys = ["cv"] + (["test"] if test is not None else [])
    fig, axes = plt.subplots(len(keys), len(results), figsize=(4 * len(results), 3.6 * len(keys)),
                             squeeze=False)
    for i, key in enumerate(keys):
        for ax, r in zip(axes[i], results):
            cm = r[key]["cm"]
            ax.imshow(cm, cmap="Blues")
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, cm[a, b], ha="center", va="center",
                            color="white" if cm[a, b] > cm.max() / 2 else "black")
            ax.set_xticks([0, 1], CLASSES)
            ax.set_yticks([0, 1], CLASSES)
            ax.set_xlabel("predicho")
            ax.set_ylabel("real")
            ax.set_title(f"{r['modelo']} ({'validación' if key == 'cv' else 'test'})\n"
                         f"exactitud balanceada {r[key]['exactitud_bal']:.3f}")
    plt.tight_layout()
    fig.savefig(OUT_DIR / f"confusion_{tag}.png", dpi=120)

    if test is not None:
        sessions = [s["sesion"] for s in test.sessions]
        fig, axes = plt.subplots(len(sessions), 1, figsize=(11, 1.5 * len(sessions) + 1), sharex=True,
                                 squeeze=False)
        for ax, sess in zip(axes[:, 0], sessions):
            m = test.groups == sess
            for k, r in enumerate(results):
                p = smooth_votes(r["test"]["pred"][m], 5)
                ax.plot(np.arange(m.sum()) * test.wcfg.hop / 100, p + 0.05 * k, lw=1.0, label=r["modelo"])
            ax.axhline(test.y[m][0], color="k", ls="--", lw=0.8)
            ax.set_yticks([0, 1], CLASSES, fontsize=8)
            ax.set_title(sess, fontsize=9, loc="left")
        axes[0, 0].legend(fontsize=7, ncol=len(results), loc="center right")
        axes[-1, 0].set_xlabel("tiempo (s); línea discontinua = clase real; decisión suavizada (5 votos)")
        plt.tight_layout()
        fig.savefig(OUT_DIR / f"test_tiempo_{tag}.png", dpi=110)
    print(f"Gráficas en {OUT_DIR}\\confusion_{tag}.png" + (f" y test_tiempo_{tag}.png" if test else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registro", default="datos/registro_sesiones.csv")
    ap.add_argument("--test", nargs="*", default=[], help="sesiones apartadas para el test final")
    ap.add_argument("--features", choices=FEATURE_SETS, default=WindowConfig.feature_set)
    ap.add_argument("--win", type=int, default=WindowConfig.length, help="salidas por ventana (100 = 1 s)")
    ap.add_argument("--hop", type=int, default=WindowConfig.hop, help="salto entre ventanas")
    ap.add_argument("--smooth", type=int, default=5, help="ventanas en el voto mayoritario")
    ap.add_argument("--models", nargs="*", default=list(make_models()), choices=list(make_models()))
    ap.add_argument("--tune", action="store_true", help="hiperparámetros por validación anidada (más lento)")
    ap.add_argument("--plot", action="store_true", help="guardar gráficas en tools/resultados")
    args = ap.parse_args()

    warnings.filterwarnings("ignore", category=UserWarning)
    wcfg = WindowConfig(args.win, args.hop, feature_set=args.features)
    print(f"Preprocesamiento: {PREPROC_CFG}")
    print(f"Ventana: {wcfg.length} salidas, salto {wcfg.hop}, características '{wcfg.feature_set}'")
    ds = build_dataset(args.registro, wcfg)

    all_names = [s["sesion"] for s in ds.sessions]
    test_names = {n for n in all_names
                  if any(n == Path(t).stem or n.endswith("_" + Path(t).stem) for t in args.test)}
    missing = [t for t in args.test if not any(n == Path(t).stem or n.endswith("_" + Path(t).stem)
                                               for n in all_names)]
    if missing:
        raise SystemExit(f"sesiones de test no encontradas (¿usar = si?): {missing}")
    train = ds.subset(set(all_names) - test_names)
    test = ds.subset(test_names) if test_names else None

    print("\nEntrenamiento / validación:")
    check_balance(train)
    if test is not None:
        print("Test: " + ", ".join(f"{s['sesion']} ({s['clase']})" for s in test.sessions))
    print(f"X entrenamiento = {train.X.shape[0]} ventanas x {train.X.shape[1]} características")

    models = make_models()
    results = []
    for name in args.models:
        print(f"evaluando {name}...")
        base, grid = models[name]
        results.append(evaluate(train, test, name, base, grid, args.tune, args.smooth))

    print_report(train, test, results, args.smooth)
    tag = f"{args.features}_w{args.win}" + ("_tune" if args.tune else "")
    save_results(train, test, results, tag)
    if args.plot:
        plot_results(train, test, results, tag)


if __name__ == "__main__":
    main()
