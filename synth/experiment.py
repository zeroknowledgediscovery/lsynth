import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parent

def run_experiment(INPUT_CSV, N_SYNTHETIC, OUTPUT_DIR, DROP_COLUMNS,
                   MISSING_TOKENS, CTAB_EPOCHS, RSCRIPT=None):
    source_csv = Path(INPUT_CSV).expanduser().resolve(strict=True)
    if not isinstance(N_SYNTHETIC, int) or isinstance(N_SYNTHETIC, bool) or N_SYNTHETIC < 1:
        raise ValueError("Set N_SYNTHETIC to a positive integer.")
    if not isinstance(CTAB_EPOCHS, int) or isinstance(CTAB_EPOCHS, bool) or CTAB_EPOCHS < 1:
        raise ValueError("Set CTAB_EPOCHS to a positive integer.")
    rscript = shutil.which(RSCRIPT or os.environ.get("RSCRIPT") or "Rscript")
    if not rscript:
        raise RuntimeError("Install R and set RSCRIPT to the Rscript executable.")
    subprocess.run([rscript, "-e", "stopifnot(requireNamespace('synthpop', quietly=TRUE))"], check=True)
    output_dir = Path(OUTPUT_DIR).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(input=str(source_csv), output=str(output_dir), count=N_SYNTHETIC,
                    drop=DROP_COLUMNS, missing=MISSING_TOKENS, epochs=CTAB_EPOCHS)
    env = dict(os.environ, RSCRIPT=rscript)
    with TemporaryDirectory(prefix="survey-fidelity-") as tmp:
        # The enclosing temporary directory also contains the CTAB-GAN checkpoint.
        run_dir = Path(tmp) / "experiment"
        run_dir.mkdir()
        shutil.copytree(PROJECT_ROOT / "scripts", run_dir / "scripts",
                        ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(PROJECT_ROOT / "execute_experiment.py", run_dir / "execute_experiment.py")
        (run_dir / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
        log_path = output_dir / "experiment_debug.log"

        with open(log_path, "w") as log:
            result = subprocess.run(
                [sys.executable, "-u", str(run_dir / "execute_experiment.py")],
                cwd=run_dir,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True
            )
        
        if result.returncode != 0:
            raise RuntimeError(
                f"Experiment failed:\n{log_path.read_text(errors='replace')}"
            )
    return output_dir
