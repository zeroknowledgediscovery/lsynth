import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "scripts/year_radars"))
import run as pipeline

settings = json.loads((root / "settings.json").read_text())
survey = pd.read_csv(settings["input"], dtype=str, keep_default_na=False)
survey = survey.drop(columns=settings["drop"]).replace(dict.fromkeys(settings["missing"], ""))
train_ids = np.random.default_rng(pipeline.gd.SEED).permutation(len(survey))[:len(survey)//2]
if len(train_ids) < 20:
    raise ValueError("At least 40 rows are required for the held-out evaluation.")
train = survey.iloc[train_ids]
columns = [c for c in survey if train[c].nunique(dropna=False) > 1]
if len(columns) < 2:
    raise ValueError("The training split needs at least two varying survey columns.")
encoded = {}
other = "__OTHER__"
for col in columns:
    values = train[col]
    nonblank = values[values.ne("")]
    if nonblank.nunique() > 20:
        counts = nonblank.value_counts()
        keep = sorted(counts.index, key=lambda key: (-int(counts[key]), key))[:19]
        if other in set(survey[col]):
            raise ValueError(f"{col} contains the reserved grouping label {other}.")
        encoded[col] = survey[col].where(survey[col].eq("") | survey[col].isin(keep), other)
    else:
        encoded[col] = survey[col]
dataset = "survey"
relative = "data/year_radars/survey.csv"
(root / relative).parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(encoded).to_csv(root / relative, index=False)
pipeline.CTAB_EPOCHS = settings["epochs"]
# Keep the fresh fitted model with the other private temporary run files.
pipeline.ROOT = root
pipeline.gd.CONFIGS.clear()
pipeline.gd.CONFIGS[dataset] = (relative, "heldout_runs/survey/synthetic", dataset)
pipeline.gd.prepare()
pipeline.run(dataset)

destination = Path(settings["output"])
output = destination / "synthetic"
output.mkdir(exist_ok=True)
training = pipeline.read(root / "heldout_runs/survey/training.csv")
requested = settings["count"]
pipeline.gen.SEED = 16381
chow = pipeline.gen.chow_liu(training, requested, output)
chow.to_csv(output / "chow_liu_hybrid.csv", index=False)
checkpoint = root.parent / "year_checkpoints" / f"survey_ctab{pipeline.CTAB_EPOCHS}.pkl"
ctab = pipeline.gen.ctab(training, requested, pipeline.CTAB_EPOCHS, checkpoint, True)
subprocess.run([os.environ["RSCRIPT"], str(root / "scripts/generate_gss_synthpop.R"),
                str(root / "heldout_runs/survey/training.csv"), str(output),
                "survey", str(requested), "16381"], check=True, stdout=subprocess.DEVNULL)
(output / "survey_synthpop.csv").rename(output / "synthpop.csv")
ctab.to_csv(output / "ctab_gan.csv", index=False)
for method in pipeline.METHODS:
    frame = pipeline.read(output / f"{method}.csv")
    if len(frame) != requested or list(frame) != columns:
        raise RuntimeError(f"{method} output size or schema did not match the request.")
    if any(not set(frame[c]).issubset(set(training[c])) for c in columns):
        raise RuntimeError(f"{method} returned a category absent from training.")
for sidecar in output.iterdir():
    if sidecar.name not in {f"{method}.csv" for method in pipeline.METHODS}:
        if sidecar.is_file() or sidecar.is_symlink():
            sidecar.unlink()
import shutil
shutil.copyfile(root / "heldout_metrics/survey/summary.csv", destination / "heldout_summary.csv")
print(f"Exported {requested:,} rows per method from {len(columns)} encoded columns.")
