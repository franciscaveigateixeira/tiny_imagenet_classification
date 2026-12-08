"""Execute GROUP_7.ipynb end-to-end on a Modal L4 GPU with RETRAIN=False.

Mounts the read-only dataset volume `nova-dl` and our experiment outputs volume
`nova-dl-2026-12-runs`, runs every cell from top to bottom via nbclient/nbconvert,
verifies zero cell errors, and saves the executed notebook to
`/runs/outputs/GROUP_7_executed.ipynb`.
"""

import os
import time
import modal

APP_NAME = "nova-dl-2026-12-nbexec"
DATA_VOLUME_NAME = "nova-dl"
RUNS_VOLUME_NAME = "nova-dl-2026-12-runs"
OUT_ROOT = "/runs/outputs"

nb_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "tensorflow[and-cuda]",
        "keras-tuner",
        "scikit-learn",
        "pandas",
        "numpy",
        "matplotlib",
        "seaborn",
        "pillow",
        "tqdm",
        "tensorboard",
        "jupyter",
        "nbclient",
        "nbformat",
        "ipykernel",
    )
    .add_local_file(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "GROUP_7.ipynb"),
        remote_path="/root/GROUP_7_input.ipynb",
    )
)

app = modal.App(APP_NAME)
vol_data = modal.Volume.from_name(DATA_VOLUME_NAME)
vol_runs = modal.Volume.from_name(RUNS_VOLUME_NAME)


@app.function(
    image=nb_image,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=3600,
    volumes={"/data": vol_data, "/runs": vol_runs},
)
def execute_notebook():
    import json
    import shutil
    import subprocess
    import zipfile
    import nbformat

    t0 = time.time()
    vol_runs.reload()

    data_dir = "/tmp/data"
    if not os.path.isdir(os.path.join(data_dir, "images")):
        os.makedirs(data_dir, exist_ok=True)
        with zipfile.ZipFile("/data/tiny.zip") as zf:
            zf.extractall("/tmp")
        # Handle either /tmp/images or /tmp/data/images
        if os.path.isdir("/tmp/images") and not os.path.isdir(os.path.join(data_dir, "images")):
            shutil.move("/tmp/images", os.path.join(data_dir, "images"))
            for f in ("labels.csv", "README.txt"):
                if os.path.exists(f"/tmp/{f}"):
                    shutil.move(f"/tmp/{f}", os.path.join(data_dir, f))

    print("Extracted images:", len(os.listdir(os.path.join(data_dir, "images"))))

    env = os.environ.copy()
    env["PROJECT_DIR"] = "/runs"
    env["DATA_DIR"] = data_dir
    env["TF_CPP_MIN_LOG_LEVEL"] = "2"

    in_nb = "/tmp/GROUP_7.ipynb"
    out_nb = os.path.join(OUT_ROOT, "GROUP_7_executed.ipynb")
    shutil.copy("/root/GROUP_7_input.ipynb", in_nb)

    cmd = [
        "jupyter",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        "--ExecutePreprocessor.timeout=1800",
        "--ExecutePreprocessor.kernel_name=python3",
        "--output",
        out_nb,
        in_nb,
    ]
    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall_s = time.time() - t0
    print(f"nbconvert exit={res.returncode} in {wall_s/60.0:.2f} min")
    if res.stdout:
        print("STDOUT tail:", res.stdout[-1500:])
    if res.stderr:
        print("STDERR tail:", res.stderr[-2500:])
    if res.returncode != 0:
        raise RuntimeError(f"Notebook execution failed (exit {res.returncode})")

    # Audit every cell for zero errors and non-empty execution count
    nb = nbformat.read(out_nb, as_version=4)
    n_code = 0
    n_exec = 0
    errors = []
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            n_code += 1
            if cell.execution_count is not None:
                n_exec += 1
            for out in cell.outputs:
                if out.output_type == "error":
                    errors.append((idx, out.ename, out.evalue))

    vol_runs.commit()
    est_usd = round((wall_s / 3600.0) * 0.74, 4)
    summary = {
        "wall_min": round(wall_s / 60.0, 2),
        "est_usd_l4": est_usd,
        "code_cells": n_code,
        "executed_code_cells": n_exec,
        "error_cells": errors,
        "out_nb_mb": round(os.path.getsize(out_nb) / (1024 * 1024), 2),
    }
    print("EXECUTION SUMMARY:", json.dumps(summary, indent=2))
    if errors:
        raise RuntimeError(f"Notebook had cell errors: {errors}")
    return summary


@app.local_entrypoint()
def main():
    print("RESULT:", execute_notebook.remote())
