#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CoCrNi: grain-interior (GI) / grain-boundary (GB) Warren-Cowley CSRO.
Requires: pip install ovito numpy pandas

Default files:
 input/24Ni_4grain.lammpstrj
 input/33Ni_1grain.lammpstrj
 input/33Ni_4grain.lammpstrj
 input/33Ni_10grain.lammpstrj
 input/45Ni_4grain.lammpstrj

Default atom types: 1=Ni, 2=Co, 3=Cr
Default cutoff: 2.97 Angstrom; default frame: 0.

GB mask used here is an operational PTM-based estimate:
non-FCC atoms are GB candidate seeds, expanded by one cutoff-neighbor shell.
Inspect the exported mask in OVITO before interpreting the GB values. PTM non-FCC
atoms can also include stacking faults/defects; this is not a substitute for
grain-orientation-based boundary reconstruction.
33Ni_1grain is treated as a single-crystal control: GB is not defined.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ovito.io import import_file, export_file
from ovito.modifiers import PolyhedralTemplateMatchingModifier
from ovito.data import CutoffNeighborFinder

MODELS = [
    "24Ni_4grain", "33Ni_1grain", "33Ni_4grain",
    "33Ni_10grain", "45Ni_4grain"
]
ELEMENTS = ["Ni", "Co", "Cr"]


def parse_type_map(s):
    mapping = {}
    for part in s.split(","):
        k, v = part.split("=")
        mapping[int(k.strip())] = v.strip()
    if set(mapping.values()) != set(ELEMENTS):
        raise ValueError("type-map must map atom types to Ni, Co, Cr exactly once.")
    return mapping


def region_masks(data, cutoff, single_crystal=False):
    n = data.particles.count
    if single_crystal:
        z = np.zeros(n, dtype=bool)
        return z, z.copy(), np.ones(n, dtype=bool), "single-crystal control"

    # PTM structure type 1 corresponds to FCC; 0 corresponds to OTHER.
    ptm = PolyhedralTemplateMatchingModifier()
    data.apply(ptm)
    structure = np.asarray(data.particles["Structure Type"])
    seeds = structure != 1

    # Expand all non-FCC seeds by one neighbor shell, using periodic cell geometry.
    finder = CutoffNeighborFinder(cutoff, data)
    gb = seeds.copy()
    for i in range(n):
        if gb[i]:
            continue
        for neigh in finder.find(i):
            if seeds[neigh.index]:
                gb[i] = True
                break
    return seeds, gb, ~gb, "PTM non-FCC seeds + one neighbor shell"


def calc_region(data, mask, names, region_name, model, cutoff,
                bulk_c, region_c):
    eidx = {e: i for i, e in enumerate(ELEMENTS)}
    counts = np.zeros((3, 3), dtype=np.int64)
    center_counts = np.zeros(3, dtype=np.int64)
    neighbor_totals = np.zeros(3, dtype=np.int64)
    finder = CutoffNeighborFinder(cutoff, data)

    for atom_i in np.flatnonzero(mask):
        i = eidx[names[atom_i]]
        center_counts[i] += 1
        for neigh in finder.find(int(atom_i)):
            j = eidx[names[neigh.index]]
            counts[i, j] += 1
            neighbor_totals[i] += 1

    rows = []
    for i, center in enumerate(ELEMENTS):
        for j, neighbor in enumerate(ELEMENTS):
            pij = counts[i, j] / neighbor_totals[i] if neighbor_totals[i] else np.nan
            a_bulk = 1 - pij / bulk_c[j] if bulk_c[j] > 0 and np.isfinite(pij) else np.nan
            a_region = 1 - pij / region_c[j] if region_c[j] > 0 and np.isfinite(pij) else np.nan
            rows.append({
                "Model": model, "Region": region_name,
                "Center": center, "Neighbor": neighbor,
                "P_ij": pij,
                "CSRO_bulk_reference": a_bulk,
                "CSRO_region_reference": a_region,
                "Pair_count_directed": int(counts[i, j]),
                "Center_atoms": int(center_counts[i]),
                "Neighbor_total": int(neighbor_totals[i]),
                "Bulk_Cj": float(bulk_c[j]),
                "Region_Cj": float(region_c[j]),
                "Cutoff_A": cutoff
            })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="input")
    p.add_argument("--output", default="CSRO_GB_GI_results")
    p.add_argument("--cutoff", type=float, default=2.97)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--type-map", default="1=Ni,2=Co,3=Cr")
    p.add_argument("--pattern", default="{model}.lammpstrj")
    p.add_argument("--export-mask", action="store_true",
                   help="Export per-atom Region property (0=GI, 1=GB) for OVITO inspection.")
    args = p.parse_args()

    type_map = parse_type_map(args.type_map)
    inp, out = Path(args.input), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    all_rows, summary_rows, missing = [], [], []

    for model in MODELS:
        filename = inp / args.pattern.format(model=model)
        if not filename.exists():
            print("[MISSING]", filename)
            missing.append(str(filename))
            continue

        print("[PROCESS]", model)
        pipeline = import_file(str(filename), multiple_frames=True)
        if not 0 <= args.frame < pipeline.source.num_frames:
            raise IndexError(f"{model}: frame {args.frame} is outside available frames.")
        data = pipeline.compute(args.frame)

        atom_types = np.asarray(data.particles["Particle Type"])
        names = np.array([type_map.get(int(t), "UNKNOWN") for t in atom_types], dtype=object)
        if np.any(names == "UNKNOWN"):
            bad = sorted(set(atom_types[names == "UNKNOWN"].tolist()))
            raise ValueError(f"{model}: unmapped atom types {bad}; edit --type-map.")

        n = len(names)
        bulk_c = np.array([(names == e).sum() / n for e in ELEMENTS])
        single = (model == "33Ni_1grain")
        seeds, gb, gi, method = region_masks(data, args.cutoff, single)
        n_gb, n_gi = int(gb.sum()), int(gi.sum())

        gb_c = np.array([(names[gb] == e).sum() / n_gb for e in ELEMENTS]) if n_gb else np.full(3, np.nan)
        gi_c = np.array([(names[gi] == e).sum() / n_gi for e in ELEMENTS]) if n_gi else np.full(3, np.nan)

        all_rows += calc_region(data, gi, names, "GI", model, args.cutoff, bulk_c, gi_c)
        if n_gb:
            all_rows += calc_region(data, gb, names, "GB", model, args.cutoff, bulk_c, gb_c)

        summary = {
            "Model": model, "Frame": args.frame, "Atoms_total": n,
            "GB_seed_nonFCC_atoms": int(seeds.sum()), "GB_atoms": n_gb,
            "GI_atoms": n_gi, "GB_fraction_pct": 100*n_gb/n,
            "GI_fraction_pct": 100*n_gi/n, "GB_method": method,
            "Cutoff_A": args.cutoff
        }
        for k, e in enumerate(ELEMENTS):
            summary[f"Bulk_{e}_fraction"] = bulk_c[k]
            summary[f"GB_{e}_fraction"] = gb_c[k]
            summary[f"GI_{e}_fraction"] = gi_c[k]
        summary_rows.append(summary)

        if args.export_mask:
            data.particles_.create_property("Region", data=gb.astype(np.int32))
            export_file(
                data, str(out / f"{model}_GB_GI_mask.dump"), "lammps/dump",
                columns=["Particle Identifier", "Particle Type",
                         "Position.X", "Position.Y", "Position.Z", "Region"]
            )
        print(f"  N={n}; GB={n_gb} ({100*n_gb/n:.2f}%); GI={n_gi}")

    if not all_rows:
        raise RuntimeError("No model processed. Check input folder, filenames and dump format.")

    csro = pd.DataFrame(all_rows)
    summary = pd.DataFrame(summary_rows)
    csro.to_csv(out / "CSRO_GB_GI_all_pairs.csv", index=False, float_format="%.8f")
    csro[csro.Region == "GI"].to_csv(out / "CSRO_GI.csv", index=False, float_format="%.8f")
    csro[csro.Region == "GB"].to_csv(out / "CSRO_GB.csv", index=False, float_format="%.8f")
    summary.to_csv(out / "GB_GI_fraction_and_composition.csv", index=False, float_format="%.8f")

    for region in ("GI", "GB"):
        part = csro[csro.Region == region]
        for model, grp in part.groupby("Model"):
            matrix = grp.pivot(index="Center", columns="Neighbor",
                               values="CSRO_region_reference").reindex(
                                   index=ELEMENTS, columns=ELEMENTS)
            matrix.to_csv(out / f"{model}_{region}_CSRO_matrix.csv", float_format="%.8f")

    if missing:
        (out / "MISSING_INPUT_FILES.txt").write_text(
            "未找到以下输入文件：\n" + "\n".join(missing), encoding="utf-8"
        )
    print("\nCompleted. Output folder:", out.resolve())


if __name__ == "__main__":
    main()
