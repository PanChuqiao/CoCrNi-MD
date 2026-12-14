#!/usr/bin/env python3
# Batch post-processing for five Co-Cr-Ni tensile models.
# Assumes LAMMPS units metal, orthogonal box, Y-direction tension.
# Edit FILES below to match the locations of your five dump.lammpstrj files.

from pathlib import Path
import csv
import math
import sys
import numpy as np
import matplotlib.pyplot as plt

FILES = {
    "24Ni_4grain":  Path("24Ni_4grain/dump.lammpstrj"),
    "33Ni_1grain":  Path("33Ni_1grain/dump.lammpstrj"),
    "33Ni_4grain":  Path("33Ni_4grain/dump.lammpstrj"),
    "33Ni_10grain": Path("33Ni_10grain/dump.lammpstrj"),
    "45Ni_4grain":  Path("45Ni_4grain/dump.lammpstrj"),
}
TENSILE_AXIS = "y"
BAR_TO_GPA = 1.0e-4
OUTPUT_DIR = Path("VonMises_5models_results")
STRESS_COLUMNS = [f"c_stress_atom[{i}]" for i in range(1, 7)]


def read_dump(path):
    with path.open("r", encoding="utf-8", errors="replace") as f:
        while True:
            line = f.readline()
            if not line:
                return
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            step = int(f.readline().strip())
            if not f.readline().startswith("ITEM: NUMBER OF ATOMS"):
                raise ValueError(f"{path}: invalid atom-count block at step {step}")
            n_atoms = int(f.readline().strip())
            box_header = f.readline().strip()
            if not box_header.startswith("ITEM: BOX BOUNDS"):
                raise ValueError(f"{path}: invalid box block at step {step}")
            if any(v in box_header.split()[3:] for v in ("xy", "xz", "yz")):
                raise ValueError(f"{path}: triclinic box; this version expects an orthogonal box")
            bounds = []
            for _ in range(3):
                p = f.readline().split()
                bounds.append((float(p[0]), float(p[1])))
            lx, ly, lz = [b - a for a, b in bounds]

            atom_header = f.readline().strip()
            if not atom_header.startswith("ITEM: ATOMS"):
                raise ValueError(f"{path}: missing ATOMS header at step {step}")
            cols = atom_header.split()[2:]
            missing = [c for c in STRESS_COLUMNS if c not in cols]
            if missing:
                raise ValueError(f"{path}: missing {missing}; found {cols}")
            indices = [cols.index(c) for c in STRESS_COLUMNS]
            sums = np.zeros(6)
            for _ in range(n_atoms):
                values = f.readline().split()
                if not values:
                    raise ValueError(f"{path}: incomplete atom data at step {step}")
                for j, k in enumerate(indices):
                    sums[j] += float(values[k])
            yield step, lx, ly, lz, sums


def calculate_vm(sums, volume):
    # stress/atom = - virial stress * atomic volume.
    # Summing and dividing by box volume gives the pressure tensor in bar.
    # The sign reversal does not change the Von Mises magnitude.
    sxx, syy, szz, sxy, sxz, syz = -sums / volume
    vm_bar = math.sqrt(
        0.5 * ((sxx-syy)**2 + (syy-szz)**2 + (szz-sxx)**2)
        + 3.0 * (sxy**2 + sxz**2 + syz**2)
    )
    return vm_bar * BAR_TO_GPA, np.array(
        [sxx, syy, szz, sxy, sxz, syz]
    ) * BAR_TO_GPA


def process(model, path):
    if not path.is_file():
        raise FileNotFoundError(
            f"File not found: {path.resolve()}. Edit FILES at the top of the script."
        )
    rows = []
    initial_length = None
    for step, lx, ly, lz, sums in read_dump(path):
        length = {"x": lx, "y": ly, "z": lz}[TENSILE_AXIS]
        if initial_length is None:
            initial_length = length
        strain = (length - initial_length) / initial_length
        volume = lx * ly * lz
        vm, tensor = calculate_vm(sums, volume)
        rows.append({
            "Model": model, "Step": step, "Strain_Y": strain,
            "VonMises_pair_GPa": vm,
            "Sxx_pair_GPa": tensor[0], "Syy_pair_GPa": tensor[1],
            "Szz_pair_GPa": tensor[2], "Sxy_pair_GPa": tensor[3],
            "Sxz_pair_GPa": tensor[4], "Syz_pair_GPa": tensor[5],
            "Lx_A": lx, "Ly_A": ly, "Lz_A": lz, "Volume_A3": volume,
        })
    if not rows:
        raise ValueError(f"No frames found in {path}")
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows, processed = [], []
    for model, dump_path in FILES.items():
        try:
            rows = process(model, dump_path)
            write_csv(OUTPUT_DIR / f"{model}_VonMises_strain.csv", rows)
            all_rows.extend(rows)
            processed.append((model, rows))
            print(f"[OK] {model}: {len(rows)} frames")
        except Exception as e:
            print(f"[ERROR] {model}: {e}", file=sys.stderr)

    if not all_rows:
        raise SystemExit("No models processed. Check the five file paths.")

    write_csv(OUTPUT_DIR / "ALL_5_MODELS_VonMises_strain.csv", all_rows)

    plt.figure(figsize=(7.2, 5.2))
    for model, rows in processed:
        plt.plot(
            [r["Strain_Y"] for r in rows],
            [r["VonMises_pair_GPa"] for r in rows],
            linewidth=1.6, label=model
        )
    plt.xlabel("Tensile strain (Y direction)")
    plt.ylabel("Von Mises stress (GPa)")
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "ALL_5_MODELS_VonMises_strain.png", dpi=600)
    plt.close()

    print(f"Results saved in: {OUTPUT_DIR.resolve()}")
    print(f"Processed {len(processed)} of 5 models.")


if __name__ == "__main__":
    main()
