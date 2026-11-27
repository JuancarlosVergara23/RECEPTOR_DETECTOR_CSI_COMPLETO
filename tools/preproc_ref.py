"""
Referencia en Python de la cadena de preprocesamiento CSI que corre en el ESP32-C5.

    trama int8 -> bloque de 57 subportadoras -> selección de canales -> amplitud
               -> Hampel -> (PCA opcional) -> Butterworth pasa-bajos (SOS)

Dos implementaciones:
  run_fixed(): aritmética entera idéntica a components/csi_preproc (bit-exacta). Es la que
               genera el golden vector y contra la que se compara el firmware.
  run_ideal(): float64 sin cuantizar; sirve para medir el error que introduce el punto fijo.

Uso:
    python tools/preproc_ref.py datos/5g_noplot.csv [--amp exact|approx|squared] [--w 11]
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

PARAMS_JSON = Path(__file__).with_name("preproc_params.json")

# Formatos de punto fijo (deben coincidir con csi_preproc.c)
AMP_FRAC_BITS = 8           # amplitud en Q8 (variantes exact/approx); squared en Q0
APPROX_ALPHA_Q8 = 246       # alpha-max-beta-min: 0.96043 * 256
APPROX_BETA_Q8 = 102        # 0.39782 * 256
HAMPEL_MAD_SCALE_X10000 = 14826
HAMPEL_THR_FRAC_BITS = 8
PCA_FRAC_BITS = 14
SOS_FRAC_BITS = 30
IIR_IN_SHIFT = 8

AMP_VARIANTS = ("exact", "approx", "squared")
CHANSETS = ("all", "top")

COL_SEQ, COL_TS, COL_LEN, COL_DATA = 1, 8, 11, 13
TS_WRAP_US = 1 << 32        # local_timestamp del chip es uint32 en microsegundos
CLASSES = ("vacio", "ocupado")


@dataclass
class Frame:
    seq: int
    raw: np.ndarray            # int8, longitud = campo len de la trama
    ts_us: int = 0             # local_timestamp del chip


@dataclass
class Session:
    """Una fila útil de datos/registro_sesiones.csv (una captura de csi_tool.py)."""
    path: Path
    clase: str
    trim_s: float


@dataclass
class Config:
    w: int = 11
    beta_x10: int = 30
    amp: str = "exact"
    chanset: str = "all"
    pca: bool = False


# ---------------------------------------------------------------- carga

def parse_csi_row(row: list[str]) -> Frame | None:
    """Convierte una fila CSI_DATA en Frame; None si está cortada o malformada."""
    if len(row) <= COL_DATA or row[0] != "CSI_DATA":
        return None
    try:
        raw = np.array([int(v) for v in row[COL_DATA].strip("[]\"").split(",")], dtype=np.int64)
        if len(raw) != int(row[COL_LEN]) or raw.min() < -128 or raw.max() > 127:
            return None
        ts = int(row[COL_TS]) if row[COL_TS].isdigit() else 0
        return Frame(int(row[COL_SEQ]), raw.astype(np.int8), ts)
    except ValueError:
        return None


def load_frames(path: str | Path) -> list[Frame]:
    with open(path, newline="") as f:
        return [fr for fr in map(parse_csi_row, csv.reader(f)) if fr is not None]


# ---------------------------------------------------------------- registro de sesiones

def session_matches(session: Session, names: list[str] | tuple[str, ...]) -> bool:
    """¿La sesión está en `names`? Acepta '149_vacio_s10', '149_vacio_s10.csv' o 'vacio_s10'."""
    stem = session.path.stem
    return any(stem == Path(n).stem or stem.endswith("_" + Path(n).stem) for n in names)


def read_registry(path: str | Path, exclude: list[str] | tuple[str, ...] = ()) -> list[Session]:
    """Sesiones con usar=si (menos las de `exclude`); acepta ',' o ';' y rutas relativas al registro."""
    sessions = _read_registry(path)
    return [s for s in sessions if not session_matches(s, exclude)]


def _read_registry(path: str | Path) -> list[Session]:
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;")
    sessions = []
    for row in csv.DictReader(text.splitlines(), dialect=dialect):
        row = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
        if not row.get("archivo") or row.get("usar", "").lower() not in ("si", "sí"):
            continue
        clase = row.get("clase", "").lower()
        if clase not in CLASSES:
            raise SystemExit(f"{row['archivo']}: clase '{clase}' no válida (usar {' / '.join(CLASSES)})")
        trim = float(row.get("recortar_inicio_s") or 0)
        sessions.append(Session(path.parent / row["archivo"], clase, trim))
    return sessions


def trim_start(frames: list[Frame], seconds: float) -> list[Frame]:
    """Descarta los primeros `seconds` según el timestamp del chip (tolera el desborde de 32 bits)."""
    if not frames or seconds <= 0:
        return frames
    t0, limit = frames[0].ts_us, int(seconds * 1e6)
    return [fr for fr in frames if (fr.ts_us - t0) % TS_WRAP_US >= limit]


def load_session(session: Session) -> list[Frame]:
    return trim_start(load_frames(session.path), session.trim_s)


def load_params(path: Path = PARAMS_JSON) -> dict:
    return json.loads(path.read_text())


# ---------------------------------------------------------------- etapas comunes

def extract_block(raw: np.ndarray, params: dict) -> np.ndarray | None:
    """Devuelve el bloque de 57 subportadoras [Im, Re, ...] o None si la longitud no se acepta."""
    nbytes = 2 * params["raw_entries"]
    if len(raw) == nbytes:
        return raw
    if len(raw) == 2 * nbytes:
        off = params["stbc_block"] * nbytes
        return raw[off:off + nbytes]
    return None


def channel_indices(params: dict, cfg: Config) -> np.ndarray:
    return np.array(params["idx_all" if cfg.chanset == "all" else "idx_top"], dtype=np.int64)


def stack_iq(frames: list[Frame], params: dict, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Im/Re (T x K) de los canales seleccionados, solo de las tramas aceptadas."""
    blocks, seqs = [], []
    for fr in frames:
        b = extract_block(fr.raw, params)
        if b is not None:
            blocks.append(b.astype(np.int64))
            seqs.append(fr.seq)
    data = np.array(blocks)
    return data[:, 2 * idx], data[:, 2 * idx + 1], seqs


def pca_tables(params: dict, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    key = f"{cfg.chanset}_{'sq' if cfg.amp == 'squared' else 'amp'}"
    p = params["pca"][key]
    k = len(p["mu"])
    return np.array(p["w_q14"], dtype=np.int64).reshape(k, -1), np.array(p["mu"], dtype=np.int64)


def amp_frac_bits(cfg: Config) -> int:
    return 0 if cfg.amp == "squared" else AMP_FRAC_BITS


# ---------------------------------------------------------------- punto fijo (bit-exacto)

def isqrt_round_array(v: np.ndarray) -> np.ndarray:
    """round(sqrt(v)) exacto para enteros < 2^32: floor con float64 + corrección, luego redondeo."""
    r = np.floor(np.sqrt(v.astype(np.float64))).astype(np.int64)
    r -= (r * r > v)
    r += ((r + 1) * (r + 1) <= v)
    return r + (v - r * r > r)          # (r + 0.5)^2 = r^2 + r + 0.25


def amplitude_fixed(im: np.ndarray, re: np.ndarray, variant: str) -> np.ndarray:
    p = im * im + re * re
    if variant == "exact":
        return isqrt_round_array(p << (2 * AMP_FRAC_BITS))
    if variant == "approx":
        a, b = np.abs(im), np.abs(re)
        return APPROX_ALPHA_Q8 * np.maximum(a, b) + APPROX_BETA_Q8 * np.minimum(a, b)
    return p


def hampel_threshold_q8(beta_x10: int) -> int:
    return (beta_x10 * HAMPEL_MAD_SCALE_X10000 * (1 << HAMPEL_THR_FRAC_BITS) + 50000) // 100000


def hampel_fixed(x: np.ndarray, w: int, beta_x10: int) -> np.ndarray:
    """Hampel causal con retardo w//2: la salida t corresponde a la entrada t + w//2."""
    win = sliding_window_view(x, w, axis=0)                 # (T-w+1, K, w)
    med = np.median(win, axis=-1).astype(np.int64)          # w impar -> mediana entera exacta
    mad = np.median(np.abs(win - med[..., None]), axis=-1).astype(np.int64)
    center = x[w // 2: len(x) - w // 2]
    dev = np.abs(center - med)
    outlier = (dev << HAMPEL_THR_FRAC_BITS) > hampel_threshold_q8(beta_x10) * mad
    return np.where(outlier, med, center)


def pca_fixed(x: np.ndarray, w_q14: np.ndarray, mu: np.ndarray) -> np.ndarray:
    acc = (x - mu) @ w_q14
    return (acc + (1 << (PCA_FRAC_BITS - 1))) >> PCA_FRAC_BITS


def biquad_fixed(x: np.ndarray, c: np.ndarray, prime: np.ndarray) -> np.ndarray:
    """Sección SOS en forma directa I, Q30; estado inicial = prime (régimen permanente)."""
    b0, b1, b2, a1, a2 = (int(v) for v in c)
    y = np.empty_like(x)
    x1 = x2 = y1 = y2 = prime.copy()
    half = 1 << (SOS_FRAC_BITS - 1)
    for t in range(len(x)):
        acc = b0 * x[t] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        y[t] = (acc + half) >> SOS_FRAC_BITS
        x2, x1 = x1, x[t]
        y2, y1 = y1, y[t]
    return y


def iir_fixed(x: np.ndarray, sos_q30: np.ndarray, in_frac_bits: int) -> np.ndarray:
    v = x << IIR_IN_SHIFT
    prime = v[0].copy()                 # como en C: todas las secciones arrancan con la entrada de la cascada
    for sec in sos_q30:
        v = biquad_fixed(v, sec, prime)
    scale = np.float32(2.0 ** -(in_frac_bits + IIR_IN_SHIFT))
    return v.astype(np.float32) * scale


def run_fixed(frames: list[Frame], params: dict, cfg: Config) -> tuple[np.ndarray, list[int]]:
    """Salida (T' x C) float32 y el seq de la trama central de cada salida."""
    idx = channel_indices(params, cfg)
    im, re, seqs = stack_iq(frames, params, idx)
    x = hampel_fixed(amplitude_fixed(im, re, cfg.amp), cfg.w, cfg.beta_x10)
    if cfg.pca:
        x = pca_fixed(x, *pca_tables(params, cfg))
    out = iir_fixed(x, np.array(params["sos_q30"], dtype=np.int64), amp_frac_bits(cfg))
    return out, seqs[cfg.w // 2: len(seqs) - cfg.w // 2]


# ---------------------------------------------------------------- referencia ideal (float64)

def amplitude_ideal(im: np.ndarray, re: np.ndarray, variant: str) -> np.ndarray:
    p = (im * im + re * re).astype(np.float64)
    return p if variant == "squared" else np.sqrt(p)


def hampel_ideal(x: np.ndarray, w: int, beta: float) -> np.ndarray:
    win = sliding_window_view(x, w, axis=0)
    med = np.median(win, axis=-1)
    mad = np.median(np.abs(win - med[..., None]), axis=-1)
    center = x[w // 2: len(x) - w // 2]
    return np.where(np.abs(center - med) > beta * 1.4826 * mad, med, center)


def iir_ideal(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    from scipy.signal import sosfilt, sosfilt_zi
    zi = sosfilt_zi(sos)[:, :, None] * x[0][None, None, :]
    return sosfilt(sos, x, axis=0, zi=zi)[0]


def run_ideal(frames: list[Frame], params: dict, cfg: Config) -> np.ndarray:
    idx = channel_indices(params, cfg)
    im, re, _ = stack_iq(frames, params, idx)
    x = hampel_ideal(amplitude_ideal(im, re, cfg.amp), cfg.w, cfg.beta_x10 / 10)
    if cfg.pca:
        w_q14, mu = pca_tables(params, cfg)
        mu_units = mu / (1 << amp_frac_bits(cfg))
        x = (x - mu_units) @ (w_q14 / (1 << PCA_FRAC_BITS))
    return iir_ideal(x, np.array(params["sos"], dtype=np.float64))


# ---------------------------------------------------------------- informe

def relative_error(a: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    """(error máximo relativo al rango RMS de la señal, RMS relativo)."""
    scale = max(float(np.sqrt(np.mean(ref ** 2))), 1e-12)
    err = np.abs(a.astype(np.float64) - ref)
    return float(err.max() / scale), float(np.sqrt(np.mean(err ** 2)) / scale)


def approx_amplitude_error(frames: list[Frame], params: dict) -> tuple[float, float]:
    """Error relativo de alpha-max-beta-min frente a sqrt exacta (máximo, medio)."""
    im, re, _ = stack_iq(frames, params, np.array(params["idx_all"]))
    exact = np.sqrt((im * im + re * re).astype(np.float64))
    approx = amplitude_fixed(im, re, "approx") / (1 << AMP_FRAC_BITS)
    ok = exact > 0
    rel = np.abs(approx[ok] - exact[ok]) / exact[ok]
    return float(rel.max()), float(rel.mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--w", type=int, default=11)
    ap.add_argument("--beta-x10", type=int, default=30)
    ap.add_argument("--amp", choices=AMP_VARIANTS, default="exact")
    ap.add_argument("--chanset", choices=CHANSETS, default="all")
    ap.add_argument("--pca", action="store_true")
    args = ap.parse_args()

    cfg = Config(args.w, args.beta_x10, args.amp, args.chanset, args.pca)
    params = load_params()
    frames = load_frames(args.csv)
    fixed, seqs = run_fixed(frames, params, cfg)
    ideal = run_ideal(frames, params, cfg)
    e_max, e_rms = relative_error(fixed, ideal)
    print(f"{len(frames)} tramas, {len(seqs)} salidas x {fixed.shape[1]} canales, cfg={cfg}")
    print(f"punto fijo vs float64: error max {e_max:.2e}, RMS {e_rms:.2e} (relativo al RMS de la señal)")
    a_max, a_mean = approx_amplitude_error(frames, params)
    print(f"alpha-max-beta-min vs sqrt: error relativo max {a_max:.2%}, medio {a_mean:.2%}")


if __name__ == "__main__":
    main()
