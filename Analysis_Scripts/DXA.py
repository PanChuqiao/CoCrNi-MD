#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Five-model FCC-DXA batch analysis, limited to tensile strain <= 0.15.
Run from D:\\CSRO:
    python calculate_dxa_5models_to_015.py

Input folder:
    input\\<model>.lammpstrj

Outputs:
    DXA_results\\<model>_DXA.csv
    DXA_results\\ALL_5_MODELS_DXA.csv
    DXA_results\\Total_dislocation_density.csv
    DXA_results\\Shockley_partial_density.csv
"""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from ovito.io import import_file
from ovito.modifiers import DislocationAnalysisModifier

MODELS = [
    "24Ni_4grain",
    "33Ni_1grain",
    "33Ni_4grain",
    "33Ni_10grain",
    "45Ni_4grain",
]
SHOCKLEY_KEY = "DislocationAnalysis.length.1/6<112>"


def find_dump(input_dir: Path, model: str) -> Path:
    for suffix in (".lammpstrj", ".dump", ".lammpstrj.gz"):
        path = input_dir / f"{model}{suffix}"
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Cannot find {model} in {input_dir}. Expected {model}.lammpstrj."
    )


def scalar(attrs, key, default=0.0):
    try:
        return float(attrs.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def analyze_model(model, dump_path, output_dir, max_strain, strain_source):
    print(f"\n[{model}] {dump_path}", flush=True)
    pipeline = import_file(str(dump_path), multiple_frames=True)

    dxa = DislocationAnalysisModifier()
    dxa.input_crystal_structure = DislocationAnalysisModifier.Lattice.FCC
    pipeline.modifiers.append(dxa)

    nframes = pipeline.source.num_frames
    if nframes < 1:
        raise RuntimeError(f"No readable frames in {dump_path.name}")

    rows = []
    initial_ly = None

    # Process sequentially and stop at the first frame beyond 0.15 strain.
    # In cell-y mode, the cutoff is based on the actual Y cell length.
    # In none mode, use the agreed 151 frames: indices 0 through 150.
    frame_limit = min(nframes, 151) if strain_source == "none" else nframes

    for frame in range(frame_limit):
        data = pipeline.compute(frame)
        if data.cell is None:
            raise RuntimeError(f"{model}, frame {frame}: simulation cell missing")

        cell_matrix = np.asarray(data.cell[...])
        ly = float(np.linalg.norm(cell_matrix[:, 1]))
        if initial_ly is None:
            initial_ly = ly

        strain_y = (ly - initial_ly) / initial_ly if initial_ly else np.nan

        if strain_source == "cell-y" and strain_y > max_strain + 1.0e-10:
            del data
            print(
                f"  stopping before frame {frame}: strain {strain_y:.6f} "
                f"exceeds {max_strain:.3f}",
                flush=True,
            )
            break
        if strain_source == "none":
            strain_y = np.nan

        attrs = data.attributes
        total_length = scalar(attrs, "DislocationAnalysis.total_line_length")
        volume = scalar(attrs, "DislocationAnalysis.cell_volume", data.cell.volume)
        shockley_length = scalar(attrs, SHOCKLEY_KEY)

        if volume <= 0:
            raise RuntimeError(f"{model}, frame {frame}: invalid cell volume {volume}")

        rows.append({
            "Model": model,
            "Frame": frame,
            "Timestep": int(attrs.get("Timestep", frame)),
            "Strain_Y": strain_y,
            "Ly_A": ly,
            "Cell_volume_A3": volume,
            "Total_line_length_A": total_length,
            "Total_dislocation_density_A-2": total_length / volume,
            "Shockley_line_length_A": shockley_length,
            "Shockley_partial_density_A-2": shockley_length / volume,
        })

        print(
            f"  processed frame {frame + 1} | strain="
            f"{strain_y:.6f}" if np.isfinite(strain_y)
            else f"  processed frame {frame + 1} | strain not derived from cell",
            flush=True,
        )
        del data

    if not rows:
        raise RuntimeError(f"No frames at or below strain {max_strain} in {dump_path}")

    result = pd.DataFrame(rows)
    result.to_csv(
        output_dir / f"{model}_DXA.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(
        f"  saved {len(result)} frames; final strain="
        f"{result['Strain_Y'].iloc[-1]}",
        flush=True,
    )
    return result


def make_origin_table(combined, value_column, y_label):
    # Separate X columns per model avoid requiring identical strain values.
    table = pd.DataFrame({"Frame": sorted(combined["Frame"].unique())})
    for model in MODELS:
        part = combined.loc[
            combined["Model"] == model,
            ["Frame", "Strain_Y", value_column],
        ].copy()
        part = part.rename(columns={
            "Strain_Y": f"Strain_{model}",
            value_column: f"{model}_{y_label}",
        })
        table = table.merge(part, on="Frame", how="left")
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="input")
    parser.add_argument("--output", default="DXA_results")
    parser.add_argument("--max-strain", type=float, default=0.15)
    parser.add_argument(
        "--strain-source",
        choices=["cell-y", "none"],
        default="cell-y",
        help=(
            "cell-y: calculate strain from (Ly-Ly0)/Ly0 and stop at 0.15; "
            "none: process at most 151 frames, leaving strain blank."
        ),
    )
    args = parser.parse_args()

    input_dir = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input folder does not exist: {input_dir}")

    results = []
    for model in MODELS:
        dump_path = find_dump(input_dir, model)
        results.append(
            analyze_model(
                model, dump_path, output_dir,
                args.max_strain, args.strain_source
            )
        )

    combined = pd.concat(results, ignore_index=True)
    combined.to_csv(
        output_dir / "ALL_5_MODELS_DXA.csv",
        index=False,
        encoding="utf-8-sig",
    )

    total = make_origin_table(
        combined, "Total_dislocation_density_A-2", "Total_density_A-2"
    )
    total.to_csv(
        output_dir / "Total_dislocation_density.csv",
        index=False,
        encoding="utf-8-sig",
    )

    shockley = make_origin_table(
        combined, "Shockley_partial_density_A-2", "Shockley_density_A-2"
    )
    shockley.to_csv(
        output_dir / "Shockley_partial_density.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nDXA batch analysis completed.")
    print(f"Processed five models up to strain {args.max_strain:.3f}.")
    print(f"Results folder: {output_dir}")
    print("Density unit: A^-2")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
