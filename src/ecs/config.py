"""Where the corpora live, and the label vocabulary shared across them."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_root(here: Path = REPO_ROOT) -> Path:
    """The main checkout, also when ``here`` is a linked worktree of it.

    Untracked data sits in the main checkout only.  A linked worktree's ``.git`` file
    names the main checkout's git directory, as an absolute path or, under
    ``worktree.useRelativePaths``, relative to the worktree.
    """
    marker = here / ".git"
    if not marker.is_file():
        return here
    gitdir = Path(os.path.normpath(here / marker.read_text().split("gitdir:", 1)[1].strip()))
    if gitdir.parent.name != "worktrees":
        return here
    return gitdir.parent.parent.parent


def data_root() -> Path:
    """``ECS_DATA`` when set, else ``data/`` of the main checkout."""
    return Path(os.environ.get("ECS_DATA", repo_root() / "data")).expanduser()


# Every corpus and derived file this repository keeps outside git sits under here.
DATA = data_root()

# The cardiodb checkout whose store holds PTB-XL, SPH, ACS-ECG and the Challenge-2021
# partitions; ``ecs.store`` reads them through it, never from a publisher's files.
# By default the sibling of this repository's main checkout.
CARDIODB_PROJECT = Path(os.environ.get("ECS_CARDIODB_PROJECT", repo_root().parent / "cardiodb"))
# The oldest cardiodb commit ``ecs.store`` reads through: cardiodb#148, whose
# ``load_many(..., samples="published")`` returns SPH's float16 as published.
# ``ecs.store`` refuses a checkout that does not contain it.
CARDIODB_PIN = "59e8f0ea7988bf845b04dc51eaa5755b24801c8f"
RESULTS_DIR = Path(os.environ.get("ECS_RESULTS_DIR", REPO_ROOT / "results"))

# The publishers' raw corpora sit in cardiodb's own data/raw, one folder per corpus;
# CARDIODB_RAW_DIR (cardiodb's own variable) moves them all.  Each ECS_* below still wins.
CARDIODB_RAW = Path(
    os.environ.get("CARDIODB_RAW_DIR", CARDIODB_PROJECT / "data" / "raw")
).expanduser()

# MIMIC-IV-ECG v1.0 (ODbL): the metadata tables at the top, the waveforms under
# files/ in the release's own layout.  Only the records the rotation and the
# shadow run read are extracted from the release zip; see scripts/mimic_extract.py.
MIMIC_ECG_DIR = Path(os.environ.get("ECS_MIMIC_ECG_DIR", CARDIODB_RAW / "mimic-iv-ecg"))

# CODE-15% (Zenodo 4916206): exams.csv at the top.  The sampled exams the
# rotation reads are in one HDF5 file written by scripts/code15_extract.py,
# because the release's 44 GB of zipped HDF5 cannot be read in place.
CODE15_DIR = Path(os.environ.get("ECS_CODE15_DIR", CARDIODB_RAW / "code15"))
CODE15_SAMPLE = Path(
    os.environ.get("ECS_CODE15_SAMPLE", DATA / "code15-sample" / "code15_sample.h5")
)

# The CODE test set (Zenodo 3765780), its data.zip unpacked in place (data/).
CODE_TEST_DIR = Path(os.environ.get("ECS_CODE_TEST_DIR", CARDIODB_RAW / "code-test"))

# ZZU pECG (figshare 27078763): the tables at the top of the release, and the
# WFDB records unpacked from its split archive Child_ecg.z01 + Child_ecg.zip.
ZZU_DIR = Path(os.environ.get("ECS_ZZU_DIR", CARDIODB_RAW / "zzu-pecg"))
ZZU_RECORDS_DIR = Path(os.environ.get("ECS_ZZU_RECORDS_DIR", DATA / "zzu-pecg-records"))

# The MIMIC-IV patients table (hosp/patients.csv), which holds each patient's
# anchor_year_group, the only key from shifted to real calendar years.  The full
# table is credentialed; the open demo (100 patients, ODbL) has the same schema.
MIMIC_PATIENTS_CSV = Path(
    os.environ.get("ECS_MIMIC_PATIENTS_CSV", CARDIODB_RAW / "mimic-iv-demo" / "patients.csv")
)

# The published code tables the label mapping joins on, copied into the
# repository so the table can be rebuilt without a network.  Provenance,
# licence and digest of each are in mappings/NOTICE.md.
MAPPINGS_DIR = Path(os.environ.get("ECS_MAPPINGS_DIR", REPO_ROOT / "mappings"))

# The cached encoder representations.  They are large, they are not committed,
# and one machine's copy serves every checkout of this repository, so the
# default sits inside the results directory and ECS_EMBEDDINGS_DIR moves it
# somewhere shared.  A cache inside a checkout is also a cache a checkout of
# another branch will find, which is how an arm that branch does not know about
# ends up in its test run.
EMBEDDINGS_DIR = Path(os.environ.get("ECS_EMBEDDINGS_DIR", RESULTS_DIR / "embeddings"))

# PTB-XL ships the MI superclass with five subendocardial-injury statements
# folded in.  They are a different clinical entity from an infarct pattern, so
# the mapping keeps them separable rather than deciding for the caller.
PTBXL_INJURY_STATEMENTS = frozenset({"INJAS", "INJAL", "INJIN", "INJLA", "INJIL"})

# Shandong codes its diagnoses in the AHA scheme.  Category M is infarction.
SPH_MI_CODES = frozenset({"160", "161", "165", "166"})
SPH_MODIFIER_ACUTE = "330"
SPH_MODIFIER_RECENT = "331"
SPH_MODIFIER_OLD = "332"

# Chongqing codes its diagnoses as one column per finding.  AMI is the corpus's
# own acute-myocardial-infarction column and is the union of its STEMI and
# NSTEMI columns on all but two of the 17,960 labelled records.
ACS_MI_COLUMN = "AMI"
ACS_LABELLED_SPLIT = "train"
# The flags this study reads, each 0 or 1 in the publisher's CSV/train.csv.  The
# corpus's twelve vessel columns (LM to DRCA) also take the value 2, which the
# store does not keep, so they are not read through it.
ACS_FLAGS = (ACS_MI_COLUMN, "OMI", "STEMI", "NSTEMI")

# Every corpus is read at 500 Hz and cropped to ten seconds.  PTB-XL and
# Chongqing records are exactly that long; Shandong records run from ten to
# sixty seconds.
SAMPLING_RATE_HZ = 500
WINDOW_SAMPLES = 5000
N_LEADS = 12
