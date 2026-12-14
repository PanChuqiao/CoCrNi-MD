#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Five-model batch D2min and shear-strain analysis; reads existing LAMMPS dumps."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ovito.io import import_file
from ovito.modifiers import AtomicStrainModifier

MODELS = {
    "24Ni_4grain": "24Ni_4grain.lammpstrj",
    "33Ni_1grain": "33Ni_1grain.lammpstrj",
    "33Ni_4grain": "33Ni_4grain.lammpstrj",
    "33Ni_10grain": "33Ni_10grain.lammpstrj",
    "45Ni_4grain": "45Ni_4grain.lammpstrj",
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="input")
    ap.add_argument("--output", default="D2min_shear_results")
    ap.add_argument("--cutoff", type=float, default=3.0)
    ap.add_argument("--threshold", type=float, default=5.0,
                    help="D2min threshold in Angstrom^2 for high-D2min percentage")
    ap.add_argument("--strain-rate", type=float, default=1e-3,
                    help="engineering strain rate, ps^-1")
    ap.add_argument("--timestep-ps", type=float, default=0.002)
    ap.add_argument("--strain-offset", type=float, default=0.0)
    ap.add_argument("--step-origin", type=int, default=None)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()

    if args.cutoff <= 0 or args.stride < 1:
        ap.error("--cutoff must be positive and --stride must be at least 1")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    combined = []

    for model, filename in MODELS.items():
        path = Path(args.input) / filename
        if not path.exists():
            print(f"[SKIP] Missing {path}")
            continue

        print(f"\n[READ] {model}: {path}")
        pipe = import_file(str(path), multiple_frames=True)
        mod = AtomicStrainModifier(
            cutoff=args.cutoff,
            output_nonaffine_squared_displacements=True,
            eliminate_cell_deformation=True,
            select_invalid_particles=True
        )
        mod.reference = pipe.source
        mod.reference_frame = 0
        mod.use_frame_offset = False
        pipe.modifiers.append(mod)

        first = pipe.compute(0)
        first_step = int(first.attributes.get("Timestep", 0))
        origin = first_step if args.step_origin is None else args.step_origin
        rows = []

        for frame in range(0, pipe.source.num_frames, args.stride):
            data = pipe.compute(frame)
            step = int(data.attributes.get("Timestep", frame))
            strain = args.strain_offset + (
                (step - origin) * args.timestep_ps * args.strain_rate
            )
            d2 = np.asarray(data.particles["Nonaffine Squared Displacement"])
            if "Shear Strain" not in data.particles:
                raise RuntimeError(
                    f"{model}: OVITO did not produce Shear Strain. "
                    f"Available: {', '.join(data.particles.keys())}"
                )
            shear = np.asarray(data.particles["Shear Strain"])
            sel = (np.asarray(data.particles["Selection"])
                   if "Selection" in data.particles
                   else np.zeros(len(d2), dtype=int))
            valid = (sel == 0) & np.isfinite(d2) & np.isfinite(shear)
            nv = int(valid.sum())

            row = {
                "model": model, "frame": frame, "step": step, "strain": strain,
                "total_atoms": len(d2), "valid_atoms": nv,
                "invalid_atoms": len(d2) - nv,
                "mean_D2min_A2": float(np.mean(d2[valid])) if nv else np.nan,
                "high_D2min_pct": float(np.mean(d2[valid] > args.threshold) * 100) if nv else np.nan,
                "mean_shear_strain": float(np.mean(shear[valid])) if nv else np.nan,
                "cutoff_A": args.cutoff, "D2min_threshold_A2": args.threshold
            }
            rows.append(row)
            combined.append(row)

            if frame % (10 * args.stride) == 0:
                print(f"[RUN] {model}: frame {frame}/{pipe.source.num_frames-1}, "
                      f"step={step}, valid={nv}")

        pd.DataFrame(rows).to_csv(
            out / f"{model}_D2min_shear.csv", index=False, encoding="utf-8-sig"
        )
        print(f"[OK] {model}: {len(rows)} frames")

    if combined:
        pd.DataFrame(combined).to_csv(
            out / "ALL_5_MODELS_D2min_shear.csv",
            index=False, encoding="utf-8-sig"
        )
    print("[DONE] Results folder:", out.resolve())

if __name__ == "__main__":
    main()
