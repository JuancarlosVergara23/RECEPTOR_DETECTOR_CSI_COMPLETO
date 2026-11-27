"""
Genera los parámetros del preprocesamiento a partir de capturas CSI de una misma banda:
  - bloque de las tramas STBC (228 bytes) equivalente a las tramas HT20 normales (114 bytes)
  - máscara de subportadoras válidas (sin varianza o siempre en cero, p.ej. DC)
  - selección de las k subportadoras de mayor varianza
  - matrices PCA (amplitud y amplitud^2, para K completo y seleccionado)
  - coeficientes SOS del Butterworth pasa-bajos, cada sección normalizada a ganancia DC 1

Escribe components/csi_preproc/include/csi_preproc_params.h y tools/preproc_params.json.

Uso:
    python tools/gen_preproc_params.py --registro datos/registro_sesiones.csv --fs 100 --fc 10
    python tools/gen_preproc_params.py datos/a.csv datos/b.csv --fs 100     (CSV sueltos, sin recorte)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter

from preproc_ref import (AMP_FRAC_BITS, PARAMS_JSON, PCA_FRAC_BITS, SOS_FRAC_BITS, TS_WRAP_US,
                         Frame, load_frames, load_session, read_registry)

ROOT = Path(__file__).resolve().parent.parent
HEADER = ROOT / "components" / "csi_preproc" / "include" / "csi_preproc_params.h"

RAW_ENTRIES = 57            # HT20: subportadoras -28..28 (2 bytes Im,Re cada una)
MIN_VARIANCE = 1e-3
MAX_ZERO_FRACTION = 0.5


# ---------------------------------------------------------------- análisis

def amplitudes_by_length(frames: list[Frame]) -> dict[int, np.ndarray]:
    groups: dict[int, list[np.ndarray]] = {}
    for fr in frames:
        groups.setdefault(len(fr.raw), []).append(fr.raw.astype(np.float64))
    return {n: np.hypot(np.array(v)[:, 0::2], np.array(v)[:, 1::2]) for n, v in groups.items()}


def choose_stbc_block(amps: dict[int, np.ndarray]) -> int:
    """Bloque de 57 de las tramas de 228 bytes cuyo perfil medio se parece más al de 114."""
    single, stbc = amps.get(2 * RAW_ENTRIES), amps.get(4 * RAW_ENTRIES)
    if single is None or stbc is None:
        print("aviso: no hay tramas de 114 y de 228 bytes a la vez; se usa el bloque 0")
        return 0
    ref = np.log1p(single.mean(axis=0))
    dist = [np.abs(np.log1p(stbc[:, b * RAW_ENTRIES:(b + 1) * RAW_ENTRIES].mean(axis=0)) - ref).mean()
            for b in (0, 1)]
    print(f"bloque STBC: distancia al perfil de 114 bytes = {dist[0]:.3f} / {dist[1]:.3f}")
    return int(np.argmin(dist))


def merged_amplitudes(amps: dict[int, np.ndarray], block: int) -> np.ndarray:
    parts = [amps[2 * RAW_ENTRIES]] if 2 * RAW_ENTRIES in amps else []
    if 4 * RAW_ENTRIES in amps:
        parts.append(amps[4 * RAW_ENTRIES][:, block * RAW_ENTRIES:(block + 1) * RAW_ENTRIES])
    if not parts:
        raise SystemExit("no hay tramas de 114 ni de 228 bytes")
    return np.vstack(parts)


def valid_mask(amp: np.ndarray) -> np.ndarray:
    return (amp.var(axis=0) > MIN_VARIANCE) & ((amp == 0).mean(axis=0) < MAX_ZERO_FRACTION)


def top_variance(amp: np.ndarray, idx_all: np.ndarray, k: int) -> np.ndarray:
    var = amp[:, idx_all].var(axis=0)
    return np.sort(idx_all[np.argsort(var)[::-1][:k]])


def pca_fit(x: np.ndarray, n_comp: int, mu_scale: float) -> dict:
    """W (K x C) en Q14 y media en las unidades de la variante de amplitud."""
    mu = x.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov(x - mu, rowvar=False))
    order = np.argsort(evals)[::-1][:n_comp]
    w = evecs[:, order]
    w *= np.sign(w[np.argmax(np.abs(w), axis=0), np.arange(w.shape[1])])   # signo determinista
    explained = evals[order].sum() / evals.sum()
    w_q14 = np.clip(np.round(w * (1 << PCA_FRAC_BITS)), -32768, 32767).astype(int)
    return {"w_q14": w_q14.ravel().tolist(), "mu": np.round(mu * mu_scale).astype(int).tolist(),
            "explained": float(explained)}


def butter_sos(order: int, fc: float, fs: float) -> tuple[np.ndarray, np.ndarray]:
    sos = butter(order, fc, btype="low", fs=fs, output="sos")
    for sec in sos:                                  # ganancia DC 1 por sección: rango acotado
        sec[:3] *= (1 + sec[4] + sec[5]) / sec[:3].sum()
    coeffs = sos[:, [0, 1, 2, 4, 5]]
    q30 = np.round(coeffs * (1 << SOS_FRAC_BITS)).astype(np.int64)
    if np.abs(q30).max() >= 1 << 31:
        raise SystemExit("coeficiente SOS fuera de rango Q30")
    return sos, q30


def measured_rate(frames: list[Frame]) -> float:
    """Tramas/s según el timestamp del chip."""
    if len(frames) < 2:
        return 0.0
    span_us = (frames[-1].ts_us - frames[0].ts_us) % TS_WRAP_US
    return (len(frames) - 1) / max(span_us / 1e6, 1e-9)


def load_sources(args: argparse.Namespace) -> list[tuple[str, str, list[Frame]]]:
    """(nombre, clase, tramas) desde el registro (con recorte) o desde CSV sueltos (sin recorte)."""
    if args.registro:
        sessions = read_registry(args.registro, exclude=args.excluir)
        if not sessions:
            raise SystemExit(f"{args.registro}: ninguna sesión con usar=si")
        return [(s.path.name, s.clase, load_session(s)) for s in sessions]
    return [(Path(p).name, "?", load_frames(p)) for p in args.csv]


def print_sources(sources: list[tuple[str, str, list[Frame]]]) -> None:
    for name, clase, frames in sources:
        print(f"{name:28} {clase:8} {len(frames):6} tramas, {measured_rate(frames):6.1f} tramas/s")
    for clase in sorted({c for _, c, _ in sources}):
        n = sum(len(f) for _, c, f in sources if c == clase)
        print(f"total {clase}: {n} tramas")


# ---------------------------------------------------------------- salida

def c_array(ctype: str, name: str, values: list[int], per_line: int = 12) -> str:
    rows = [", ".join(str(v) for v in values[i:i + per_line]) for i in range(0, len(values), per_line)]
    body = ",\n    ".join(rows)
    return f"static const {ctype} {name}[{len(values)}] CSI_PP_UNUSED = {{\n    {body}\n}};\n"


def write_header(p: dict, path: Path) -> None:
    sos_rows = ",\n    ".join("{" + ", ".join(str(v) for v in s) + "}" for s in p["sos_q30"])
    lines = [
        "/* Generado por tools/gen_preproc_params.py -- no editar a mano. */",
        f"/* Capturas: {', '.join(p['sources'])} */",
        "#pragma once",
        "",
        "#include <stdint.h>",
        "",
        "#if defined(__GNUC__)",
        "#define CSI_PP_UNUSED __attribute__((unused))",
        "#else",
        "#define CSI_PP_UNUSED",
        "#endif",
        "",
        f"#define CSI_PP_RAW_ENTRIES      {p['raw_entries']}",
        f"#define CSI_PP_STBC_BLOCK       {p['stbc_block']}   /* bloque de 57 usado en tramas de 228 bytes */",
        f"#define CSI_PP_K_ALL            {len(p['idx_all'])}",
        f"#define CSI_PP_K_TOP            {len(p['idx_top'])}",
        f"#define CSI_PP_PCA_COMPONENTS   {p['pca_components']}",
        f"#define CSI_PP_IIR_SECTIONS     {len(p['sos_q30'])}",
        f"#define CSI_PP_IIR_ORDER        {p['order']}",
        f"#define CSI_PP_FS_HZ            {p['fs']:g}",
        f"#define CSI_PP_FC_HZ            {p['fc']:g}",
        "",
        "/* Las tablas solo se definen en csi_preproc.c */",
        "#ifdef CSI_PP_DEFINE_TABLES",
        "",
        c_array("uint8_t", "csi_pp_idx_all", p["idx_all"]),
        c_array("uint8_t", "csi_pp_idx_top", p["idx_top"]),
    ]
    for key, pca in p["pca"].items():
        lines.append(f"/* PCA {key}: W[k][c] Q14, varianza explicada {pca['explained']:.3f} */")
        lines.append(c_array("int16_t", f"csi_pp_pca_w_{key}", pca["w_q14"]))
        lines.append(c_array("int32_t", f"csi_pp_pca_mu_{key}", pca["mu"]))
    lines += [
        "/* SOS Q30 por sección: b0, b1, b2, a1, a2 (a0 = 1) */",
        f"static const int32_t csi_pp_sos_q30[{len(p['sos_q30'])}][5] CSI_PP_UNUSED = {{\n    {sos_rows}\n}};",
        "",
        "#endif /* CSI_PP_DEFINE_TABLES */",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="*", default=["datos/5g_noplot.csv", "datos/5g_vacio_01.csv"])
    ap.add_argument("--registro", help="registro_sesiones.csv: usa las sesiones con usar=si y recorta su inicio")
    ap.add_argument("--excluir", nargs="*", default=[],
                    help="sesiones que no se usan para ajustar la PCA (p. ej. las de test)")
    ap.add_argument("--fs", type=float, default=100.0, help="tasa de transmisión (CONFIG_CSI_PING_HZ)")
    ap.add_argument("--fc", type=float, default=10.0)
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--k", type=int, default=16, help="subportadoras en la selección top-k")
    ap.add_argument("--pca-components", type=int, default=8)
    args = ap.parse_args()

    sources = load_sources(args)
    print_sources(sources)
    frames = [fr for _, _, session_frames in sources for fr in session_frames]
    amps = amplitudes_by_length(frames)
    print("tramas por longitud:", {n: len(a) for n, a in amps.items()})

    block = choose_stbc_block(amps)
    amp = merged_amplitudes(amps, block)
    idx_all = np.flatnonzero(valid_mask(amp))
    idx_top = top_variance(amp, idx_all, min(args.k, len(idx_all)))
    print(f"K válidas {len(idx_all)}/{RAW_ENTRIES}, excluidas {sorted(set(range(RAW_ENTRIES)) - set(idx_all))}")
    print(f"top-{len(idx_top)}: {idx_top.tolist()}")

    q_amp = float(1 << AMP_FRAC_BITS)
    n_comp = min(args.pca_components, len(idx_top))
    pca = {f"{name}_{kind}": pca_fit(amp[:, idx] ** power, n_comp, scale)
           for name, idx in (("all", idx_all), ("top", idx_top))
           for kind, power, scale in (("amp", 1, q_amp), ("sq", 2, 1.0))}
    sos, sos_q30 = butter_sos(args.order, args.fc, args.fs)

    params = {
        "sources": [name for name, _, _ in sources], "raw_entries": RAW_ENTRIES, "stbc_block": block,
        "idx_all": idx_all.tolist(), "idx_top": idx_top.tolist(),
        "pca_components": n_comp, "pca": pca,
        "fs": args.fs, "fc": args.fc, "order": args.order,
        "sos": sos.tolist(), "sos_q30": sos_q30.tolist(),
    }
    PARAMS_JSON.write_text(json.dumps(params, indent=1))
    write_header(params, HEADER)
    print(f"escrito {HEADER.relative_to(ROOT)} y {PARAMS_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
