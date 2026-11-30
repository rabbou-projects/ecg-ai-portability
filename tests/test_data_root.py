"""The data folder is data/ of the main checkout, from any worktree, unless ECS_DATA moves it."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from ecs import config


def test_the_default_is_the_data_folder_of_a_checkout_of_this_repository(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ECS_DATA", raising=False)
    root = config.repo_root()
    assert config.data_root() == root / "data"
    assert (root / "pyproject.toml").is_file()
    assert (root / ".git").exists()


def test_a_linked_worktree_resolves_to_the_main_checkout(tmp_path: Path) -> None:
    main, linked = tmp_path / "main", tmp_path / "main/.claude/worktrees/w"
    (main / ".git/worktrees/w").mkdir(parents=True)
    linked.mkdir(parents=True)
    (linked / ".git").write_text(f"gitdir: {main / '.git/worktrees/w'}\n")
    assert config.repo_root(linked) == main
    assert config.repo_root(main) == main


def test_a_relative_gitdir_is_read_from_the_worktree(tmp_path: Path) -> None:
    """git worktree.useRelativePaths writes the gitdir relative to the worktree."""
    main = tmp_path / "main"
    linked = main / ".claude/worktrees/w"
    (main / ".git/worktrees/w").mkdir(parents=True)
    linked.mkdir(parents=True)
    (linked / ".git").write_text("gitdir: ../../../.git/worktrees/w\n")
    assert config.repo_root(linked) == main


def test_a_git_file_that_is_not_a_worktree_keeps_its_own_folder(tmp_path: Path) -> None:
    """A submodule's .git file points into .git/modules, not .git/worktrees."""
    (tmp_path / ".git").write_text("gitdir: ../.git/modules/sub\n")
    assert config.repo_root(tmp_path) == tmp_path


def test_ecs_data_wins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ECS_DATA", str(tmp_path / "elsewhere"))
    assert config.data_root() == tmp_path / "elsewhere"
    monkeypatch.setenv("ECS_DATA", "~/somewhere")
    assert config.data_root() == Path.home() / "somewhere"


def test_ecs_cardiodb_project_wins(tmp_path: Path) -> None:
    """A store moved off the sibling folder is still found; else every corpus read fails.

    The default is read at import, so it is read in a fresh interpreter."""
    code = "from ecs import config; print(config.CARDIODB_PROJECT)"
    env = {"ECS_CARDIODB_PROJECT": str(tmp_path / "elsewhere")}
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == str(tmp_path / "elsewhere")


def test_the_derived_data_defaults_under_the_data_folder(tmp_path: Path) -> None:
    code = (
        "from ecs.echonext import DERIVED_DIR; from ecs.embedding_store import STORE_DIR;"
        "print(DERIVED_DIR, STORE_DIR, sep='\\n')"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code],
        env={"ECS_DATA": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.split() == [
        str(tmp_path / "echonext-derived"),
        str(tmp_path / "ecg-embeddings"),
    ]


def test_no_corpus_default_reads_the_home_data_folder(tmp_path: Path) -> None:
    """~/data was the old home of every corpus; it is now only links that are going away.

    Raw corpora default to cardiodb's data/raw (CARDIODB_RAW_DIR), derived files to DATA."""
    names = (
        "MIMIC_ECG_DIR CODE15_DIR CODE15_SAMPLE CODE_TEST_DIR ZZU_DIR ZZU_RECORDS_DIR "
        "MIMIC_PATIENTS_CSV"
    )
    code = (
        "from ecs import config; from ecs.echonext import ECHONEXT_DIR;"
        f"print(*[getattr(config, n) for n in {names.split()!r}], ECHONEXT_DIR, sep='\\n')"
    )
    env = {"CARDIODB_RAW_DIR": str(tmp_path / "raw"), "ECS_DATA": str(tmp_path / "data")}
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert out.stdout.split("\n")[:-1] == [
        str(tmp_path / "raw" / "mimic-iv-ecg"),
        str(tmp_path / "raw" / "code15"),
        str(tmp_path / "data" / "code15-sample" / "code15_sample.h5"),
        str(tmp_path / "raw" / "code-test"),
        str(tmp_path / "raw" / "zzu-pecg"),
        str(tmp_path / "data" / "zzu-pecg-records"),
        str(tmp_path / "raw" / "mimic-iv-demo" / "patients.csv"),
        str(tmp_path / "raw" / "echonext"),
    ]


def test_the_raw_default_is_the_sibling_cardiodb(tmp_path: Path) -> None:
    code = "from ecs import config; print(config.CARDIODB_RAW)"
    env = {"ECS_CARDIODB_PROJECT": str(tmp_path / "cardiodb")}
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == str(tmp_path / "cardiodb" / "data" / "raw")
