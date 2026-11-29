"""``ecs.store``'s side of the cardiodb bridge, without cardiodb: the pin and the wire.

The bridge process is the boundary, so a stand-in script writes the bridge's bytes
and the real client decodes them; the pin check runs real ``git`` on tmp repos.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ecs import store
from ecs.config import N_LEADS


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env=store._without_git_env(),
    )
    return done.stdout.strip()


def _repo_with_two_commits(tmp_path: Path, name: str = "cardiodb") -> tuple[Path, str, str]:
    repo = tmp_path / name
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    _git(repo, "commit", "-q", "--allow-empty", "-m", f"{name} old")
    old = _git(repo, "rev-parse", "HEAD")
    _git(repo, "commit", "-q", "--allow-empty", "-m", f"{name} pin")
    pin = _git(repo, "rev-parse", "HEAD")
    return repo, old, pin


class TestThePin:
    def test_a_checkout_older_than_the_pin_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cardiodb checkout before #148 would read SPH rounded to the microvolt and move
        sph.npz; it must be refused, not read."""
        repo, old, pin = _repo_with_two_commits(tmp_path)
        _git(repo, "checkout", "-q", old)
        monkeypatch.setattr(store, "CARDIODB_PIN", pin)
        store._pinned.cache_clear()
        with pytest.raises(RuntimeError, match="does not contain"):
            store._command(repo)

    def test_a_checkout_at_or_after_the_pin_is_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The twin: a checkout holding the pin is let through (else nothing reads)."""
        repo, _, pin = _repo_with_two_commits(tmp_path)
        _git(repo, "commit", "-q", "--allow-empty", "-m", "later")
        monkeypatch.setattr(store, "CARDIODB_PIN", pin)
        store._pinned.cache_clear()
        assert store._command(repo)[-1] == str(store.BRIDGE)

    def test_a_git_hook_environment_does_not_redirect_the_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Under this repository's pre-push hook ``GIT_DIR`` names this repository; the
        check must still read cardiodb's checkout, or every store read is refused."""
        repo, _, pin = _repo_with_two_commits(tmp_path)
        elsewhere, _, _ = _repo_with_two_commits(tmp_path, "this-repository")
        monkeypatch.setenv("GIT_DIR", str(elsewhere / ".git"))
        monkeypatch.setattr(store, "CARDIODB_PIN", pin)
        store._pinned.cache_clear()
        assert store._command(repo)[-1] == str(store.BRIDGE)

    def test_a_folder_git_cannot_read_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An exported tree (no .git) cannot prove its commit, so it is refused too."""
        monkeypatch.setattr(store, "CARDIODB_PIN", "0" * 40)
        store._pinned.cache_clear()
        with pytest.raises(RuntimeError, match="does not contain"):
            store._command(tmp_path)


class TestWhichSamples:
    def test_sph_is_read_as_published(self) -> None:
        """SPH read harmonised is rounded to whole µV and its scores move (#35)."""
        assert store.samples_of(["figshare/sph:A00001", "figshare/sph:A00002"]) == "published"

    def test_ptbxl_and_the_challenge_are_read_harmonised(self) -> None:
        """The WFDB sources have no native float copy; published would be refused."""
        assert store.samples_of(["physionet/ptb-xl:00001_hr", "challenge-2021/cpsc:A0001"]) == (
            "harmonised"
        )

    def test_one_request_mixing_both_is_refused(self) -> None:
        """One request has one wire; a mixed one would decode half its records wrongly."""
        with pytest.raises(ValueError, match="mixes"):
            store.samples_of(["figshare/sph:A00001", "physionet/ptb-xl:00001_hr"])


# The stand-in bridge: writes, for each id, the bridge's header and samples, from
# arrays saved by the test (``.npy`` with the dtype the wire carries).
STAND_IN = """
import json, struct, sys
import numpy as np
request = json.loads(sys.stdin.read())
out = sys.stdout.buffer
for record_id in request["ids"]:
    if record_id.endswith(":missing"):
        out.write(struct.pack("<qqq", -1, 0, 0))
        continue
    wire = np.load(sys.argv[1] + "/" + request["samples"] + ".npy")
    out.write(struct.pack("<qqq", wire.shape[0], 0, 0))
    out.write(np.ascontiguousarray(wire).tobytes())
"""


@pytest.fixture
def stand_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    script = tmp_path / "bridge.py"
    script.write_text(STAND_IN)
    monkeypatch.setattr(
        store, "_command", lambda project: [sys.executable, "-I", str(script), str(tmp_path)]
    )
    return tmp_path


class TestTheWire:
    def test_published_float16_comes_back_bit_for_bit(self, stand_in: Path) -> None:
        """SPH's float16 must reach the model as h5py gave it (.astype(float32)), not
        rounded: 0.0216 mV in float16 is 0.021606445..., which 22 µV is not."""
        shipped = np.array([0.0216, 0.0208, -0.0184, 7.5], dtype=np.float16)
        published = np.tile(shipped[:, None], (1, N_LEADS))  # (samples, leads)
        np.save(stand_in / "published.npy", published.astype("<f4"))
        [(record_id, record)] = list(store.tracings(["figshare/sph:A00001"]))
        assert record_id == "figshare/sph:A00001"
        assert not isinstance(record, Exception)
        assert record.signal.dtype == np.float32
        np.testing.assert_array_equal(record.signal[0], shipped.astype(np.float32))
        assert record.signal[0, 0] != np.float32(0.022)

    def test_harmonised_microvolts_come_back_as_millivolts(self, stand_in: Path) -> None:
        """PTB-XL's int32 µV over 1000 is the float wfdb returned; a wrong scale moves
        every PTB-XL score."""
        microvolts = np.tile(np.array([[22], [-1840], [40000]], dtype="<i4"), (1, N_LEADS))
        np.save(stand_in / "harmonised.npy", microvolts)
        [(_, record)] = list(store.tracings(["physionet/ptb-xl:00001_hr"]))
        assert not isinstance(record, Exception)
        np.testing.assert_array_equal(
            record.signal[0], np.array([0.022, -1.84, 40.0], dtype=np.float32)
        )

    def test_a_record_the_store_lacks_is_an_error_in_its_place(self, stand_in: Path) -> None:
        """A missing SPH record is excluded and counted, and the read goes on."""
        np.save(stand_in / "published.npy", np.zeros((3, N_LEADS), dtype="<f4"))
        read = list(store.tracings(["figshare/sph:missing", "figshare/sph:A00001"]))
        assert isinstance(read[0][1], LookupError)
        assert not isinstance(read[1][1], Exception)
