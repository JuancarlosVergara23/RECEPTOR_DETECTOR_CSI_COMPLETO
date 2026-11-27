"""
Grafica la amplitud CSI cruda frente a la salida del preprocesamiento (Hampel + Butterworth)
e imprime cuánto ruido de alta frecuencia se elimina.

Fuentes:
  --log  salida serial del firmware en FILTERED_DEBUG (CSI_DATA + CSI_FILT del chip)
  --csv  captura RAW de csi_tool.py; el filtrado lo calcula la referencia bit-exacta (sin chip)

Uso:
    python tools/plot_filtered.py --csv datos/5g_noplot.csv
    python tools/compare_fw_vs_ref.py --port COM3 --seconds 60 --save datos/fw_debug.log
    python tools/plot_filtered.py --log datos/fw_debug.log --sc 10 30 50
    python tools/plot_filtered.py --csv datos/5g_noplot.csv --mean-only
"""
from __future__ import annotations

import argparse
import csv
import re
import struct

import numpy as np

from preproc_ref import Config, extract_block, load_frames, load_params, parse_csi_row, run_fixed

HEX32 = re.compile(r"[0-9a-f]{8}")


def raw_amplitudes(rows: list[tuple[int, np.ndarray]], params: dict, idx: np.ndarray) -> dict[int, np.ndarray]:
    out = {}
    for seq, raw in rows:
        b = extract_block(raw, params)
        if b is not None:
            b = b.astype(np.float64)
            out[seq] = np.hypot(b[2 * idx], b[2 * idx + 1])
    return out


def from_log(path: str, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Pares (crudo, filtrado del chip) alineados por seq."""
    raws, filt = [], {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("CSI_DATA"):
                fr = parse_csi_row(next(csv.reader([line])))
                if fr is not None:
                    raws.append((fr.seq, fr.raw))
            elif line.startswith("CSI_FILT"):
                row = line.split(",")
                values = row[3:]
                # Línea cortada por pérdida de bytes en el puerto: se ignora
                if len(values) != len(params["idx_all"]) or not all(HEX32.fullmatch(h) for h in values):
                    continue
                filt[int(row[2])] = np.array([struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]
                                              for h in values])
    amp = raw_amplitudes(raws, params, np.array(params["idx_all"]))
    seqs = [s for s in sorted(filt) if s in amp]
    if not seqs:
        raise SystemExit("no hay CSI_FILT emparejadas con CSI_DATA (¿modo FILTERED_DEBUG con K completo y sin PCA?)")
    return np.array([amp[s] for s in seqs]), np.array([filt[s] for s in seqs])


def from_csv(path: str, params: dict) -> tuple[np.ndarray, np.ndarray]:
    frames = load_frames(path)
    filt, seqs = run_fixed(frames, params, Config())
    amp = raw_amplitudes([(f.seq, f.raw) for f in frames], params, np.array(params["idx_all"]))
    return np.array([amp[s] for s in seqs]), filt.astype(np.float64)


def roughness(x: np.ndarray) -> float:
    """Desviación de la primera diferencia: mide el ruido trama a trama."""
    return float(np.std(np.diff(x, axis=0)))


def report(raw: np.ndarray, filt: np.ndarray) -> None:
    r_raw, r_filt = roughness(raw), roughness(filt)
    print(f"{len(raw)} tramas x {raw.shape[1]} subportadoras")
    print(f"ruido trama a trama (std de la diferencia): crudo {r_raw:.3f} -> filtrado {r_filt:.3f} "
          f"({100 * (1 - r_filt / r_raw):.1f} % menos)")
    print(f"pico a pico medio por subportadora: crudo {np.ptp(raw, axis=0).mean():.2f} -> "
          f"filtrado {np.ptp(filt, axis=0).mean():.2f}")
    print(f"nivel medio conservado: crudo {raw.mean():.2f}, filtrado {filt.mean():.2f}")


def plot_mean(ax, raw: np.ndarray, filt: np.ndarray) -> None:
    """Amplitud media de todas las subportadoras, como en csi_tool.py plot."""
    ax.plot(raw.mean(axis=1), color="0.6", lw=0.8, label="crudo")
    ax.plot(filt.mean(axis=1), color="tab:blue", lw=1.4, label="Hampel + Butterworth")
    ax.set_ylabel("amplitud media")
    ax.legend(loc="upper right", fontsize=8)


def plot(raw: np.ndarray, filt: np.ndarray, subcarriers: list[int], title: str, mean_only: bool) -> None:
    import matplotlib.pyplot as plt

    if mean_only:
        fig, ax = plt.subplots(figsize=(12, 4))
        plot_mean(ax, raw, filt)
        ax.set_title(f"{title}: amplitud media de {raw.shape[1]} subportadoras")
        ax.set_xlabel("trama")
        plt.tight_layout()
        plt.show()
        return

    fig, axes = plt.subplots(len(subcarriers) + 2, 1, figsize=(12, 5 + 2.2 * len(subcarriers)))
    vmin, vmax = np.percentile(raw, [1, 99])
    both = np.hstack([raw, np.full((len(raw), 2), np.nan), filt])
    axes[0].imshow(both.T, aspect="auto", origin="lower", cmap="viridis", vmin=vmin, vmax=vmax,
                   interpolation="nearest")
    axes[0].set_title(f"{title}: crudo (abajo) | filtrado (arriba)")
    axes[0].set_ylabel("canal")
    plot_mean(axes[1], raw, filt)
    for ax, k in zip(axes[2:], subcarriers):
        ax.plot(raw[:, k], color="0.6", lw=0.8, label="crudo")
        ax.plot(filt[:, k], color="tab:blue", lw=1.4, label="Hampel + Butterworth")
        ax.set_ylabel(f"canal {k}")
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("trama")
    plt.tight_layout()
    plt.show()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--log")
    src.add_argument("--csv")
    ap.add_argument("--sc", type=int, nargs="*", default=[5, 27, 50], help="canales a graficar (índice en K)")
    ap.add_argument("--mean-only", action="store_true", help="solo la amplitud media cruda vs filtrada")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    params = load_params()
    raw, filt = from_log(args.log, params) if args.log else from_csv(args.csv, params)
    report(raw, filt)
    if not args.no_plot:
        plot(raw, filt, [k for k in args.sc if k < raw.shape[1]], args.log or args.csv, args.mean_only)


if __name__ == "__main__":
    main()
