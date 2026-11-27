"""
Ventanas y características para el clasificador vacío / ocupado.

    sesión RAW (CSV) -> recorte inicial -> run_fixed (bit-exacto al chip: Hampel + PCA + Butterworth)
                     -> ventanas de W salidas con salto H -> características por canal

Las características son baratas de calcular en el ESP32-C5 (una pasada por la ventana, float32):
    mean   media del canal
    std    desviación estándar (poblacional)
    range  máximo - mínimo
    mad    media de |x[t] - x[t-1]|  (cuánto se mueve la señal trama a trama)

Conjuntos:
    dyn   std, range, mad        -> solo variación; no depende del nivel absoluto de la señal
    full  dyn + mean             -> añade el nivel; más información, pero más sensible a cambios
                                    de montaje/día (conviene comparar ambos)

Uso (resumen del dataset, sin entrenar):
    python tools/features.py --registro datos/registro_sesiones.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from preproc_ref import CLASSES, Config, Session, load_params, load_session, read_registry, run_fixed

CACHE_DIR = Path(__file__).with_name(".cache_preproc")
FEATURE_SETS = {
    "dyn": ("std", "range", "mad"),
    "full": ("mean", "std", "range", "mad"),
}

# Configuración final del preprocesamiento (informe, sección de configuración): w=11, beta=3.0,
# sqrt exacta, K=56, PCA de 8 componentes, Butterworth orden 5 fc=10 Hz.
PREPROC_CFG = Config(w=11, beta_x10=30, amp="exact", chanset="all", pca=True)


@dataclass(frozen=True)
class WindowConfig:
    length: int = 200           # salidas por ventana (2 s a 100 Hz)
    hop: int = 50               # salto entre ventanas (0,5 s -> 2 decisiones/s)
    max_missing: int = 5        # tramas perdidas toleradas dentro de una ventana
    feature_set: str = "full"


# ---------------------------------------------------------------- preprocesamiento (con caché)

def _cache_key(session: Session, params: dict, cfg: Config) -> str:
    st = session.path.stat()
    blob = json.dumps({
        "file": session.path.name, "size": st.st_size, "mtime": int(st.st_mtime),
        "trim": session.trim_s, "cfg": asdict(cfg),
        "params": hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest(),
    }, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def preprocess_session(session: Session, params: dict, cfg: Config = PREPROC_CFG) -> tuple[np.ndarray, np.ndarray]:
    """Salida del preprocesamiento (T x C, float32) y el seq de cada salida. Cacheado en disco."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"{session.path.stem}_{_cache_key(session, params, cfg)}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["out"], d["seqs"]
    frames = load_session(session)
    if len(frames) <= cfg.w:
        raise SystemExit(f"{session.path.name}: muy pocas tramas tras el recorte ({len(frames)})")
    out, seqs = run_fixed(frames, params, cfg)
    seqs = np.asarray(seqs, dtype=np.int64)
    np.savez(cache, out=out, seqs=seqs)
    return out, seqs


# ---------------------------------------------------------------- ventanas y características

def window_starts(seqs: np.ndarray, wcfg: WindowConfig) -> tuple[np.ndarray, int]:
    """Inicios de ventana válidos (sin huecos de seq mayores que max_missing) y cuántas se descartan."""
    starts = np.arange(0, len(seqs) - wcfg.length + 1, wcfg.hop)
    if len(starts) == 0:
        return starts, 0
    span = seqs[starts + wcfg.length - 1] - seqs[starts]
    ok = span <= (wcfg.length - 1) + wcfg.max_missing
    return starts[ok], int(np.sum(~ok))


def window_features(win: np.ndarray, feature_set: str) -> np.ndarray:
    """Características de una ventana (W x C) -> vector, agrupado por tipo: [tipo0 c0..cN, tipo1 c0..cN, ...]."""
    w = win.astype(np.float64)
    calc = {
        "mean": lambda: w.mean(axis=0),
        "std": lambda: w.std(axis=0),
        "range": lambda: w.max(axis=0) - w.min(axis=0),
        "mad": lambda: np.abs(np.diff(w, axis=0)).mean(axis=0),
    }
    return np.concatenate([calc[name]() for name in FEATURE_SETS[feature_set]])


def feature_names(n_channels: int, feature_set: str) -> list[str]:
    return [f"{name}_pc{c}" for name in FEATURE_SETS[feature_set] for c in range(n_channels)]


def session_features(out: np.ndarray, seqs: np.ndarray, wcfg: WindowConfig) -> tuple[np.ndarray, int]:
    starts, dropped = window_starts(seqs, wcfg)
    if len(starts) == 0:
        return np.empty((0, out.shape[1] * len(FEATURE_SETS[wcfg.feature_set]))), dropped
    X = np.array([window_features(out[s:s + wcfg.length], wcfg.feature_set) for s in starts])
    return X, dropped


# ---------------------------------------------------------------- dataset completo

@dataclass
class Dataset:
    X: np.ndarray               # (N ventanas x F)
    y: np.ndarray               # 0 = vacio, 1 = ocupado
    groups: np.ndarray          # nombre de la sesión de cada ventana
    names: list[str]            # nombres de las características
    sessions: list[dict]        # resumen por sesión
    wcfg: WindowConfig

    def subset(self, session_names: set[str]) -> "Dataset":
        """Solo las ventanas de las sesiones indicadas (por nombre sin extensión)."""
        m = np.isin(self.groups, list(session_names))
        return Dataset(self.X[m], self.y[m], self.groups[m], self.names,
                       [s for s in self.sessions if s["sesion"] in session_names], self.wcfg)


def build_dataset(registro: str | Path, wcfg: WindowConfig, verbose: bool = True) -> Dataset:
    sessions = read_registry(registro)
    if not sessions:
        raise SystemExit(f"{registro}: no hay sesiones con usar = si")
    params = load_params()
    Xs, ys, gs, info = [], [], [], []
    n_channels = 0
    for s in sessions:
        out, seqs = preprocess_session(s, params)
        n_channels = out.shape[1]
        X, dropped = session_features(out, seqs, wcfg)
        label = CLASSES.index(s.clase)
        Xs.append(X)
        ys.append(np.full(len(X), label))
        gs.append(np.full(len(X), s.path.stem, dtype=object))
        lost = int(np.sum(np.maximum(np.diff(seqs) - 1, 0)))
        info.append({"sesion": s.path.stem, "clase": s.clase, "salidas": len(out),
                     "ventanas": len(X), "ventanas_descartadas": dropped, "tramas_perdidas": lost})
        if verbose:
            warn = "  <- huecos de seq" if lost else ""
            print(f"  {s.path.stem:22s} {s.clase:8s} {len(out):6d} salidas -> {len(X):4d} ventanas"
                  f" ({dropped} descartadas){warn}")
    ds = Dataset(np.vstack(Xs), np.concatenate(ys), np.concatenate(gs),
                 feature_names(n_channels, wcfg.feature_set), info, wcfg)
    return ds


def check_balance(ds: Dataset) -> None:
    per_class = {c: sum(1 for s in ds.sessions if s["clase"] == c) for c in CLASSES}
    print(f"sesiones por clase: {per_class} | ventanas: "
          f"{ {c: int(np.sum(ds.y == i)) for i, c in enumerate(CLASSES)} }")
    if min(per_class.values()) < 2:
        raise SystemExit("hacen falta al menos 2 sesiones de cada clase para validar por sesión")
    if min(per_class.values()) < 5:
        print("AVISO: con menos de ~5 sesiones por clase los resultados son orientativos")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registro", default="datos/registro_sesiones.csv")
    ap.add_argument("--win", type=int, default=WindowConfig.length)
    ap.add_argument("--hop", type=int, default=WindowConfig.hop)
    ap.add_argument("--features", choices=FEATURE_SETS, default=WindowConfig.feature_set)
    args = ap.parse_args()
    wcfg = WindowConfig(args.win, args.hop, feature_set=args.features)
    ds = build_dataset(args.registro, wcfg)
    check_balance(ds)
    print(f"X = {ds.X.shape[0]} ventanas x {ds.X.shape[1]} características ({args.features})")
    for i, c in enumerate(CLASSES):
        m = ds.X[ds.y == i].mean(axis=0)
        print(f"  media {c:8s}: " + " ".join(f"{n}={v:.2f}" for n, v in list(zip(ds.names, m))[:8]) + " ...")


if __name__ == "__main__":
    main()
