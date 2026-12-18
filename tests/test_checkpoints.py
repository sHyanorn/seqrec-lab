import csv
import hashlib
import shutil
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import checkpoints  # noqa: E402

RUN_FILES = ("best.pt", "config.json", "manifest.json", "summary.json")


def _archive(root: Path) -> tuple[Path, Path]:
    """A small archive of run directories with files the manifest leaves out, and the
    manifest of the rest."""
    runs = root / "runs"
    lines = []
    for batch in ("m3-final-a", "m3-final-b"):
        for run in ("x-s1", "x-s2", "y-s1"):
            for i, name in enumerate((*RUN_FILES, "test_ranks.npz")):
                path = runs / batch / run / name
                path.parent.mkdir(parents=True, exist_ok=True)
                data = f"{batch}/{run}/{name}".encode() * (1 + 40 * i)
                path.write_bytes(data)
                if name in RUN_FILES:
                    lines.append(f"{hashlib.sha256(data).hexdigest()}  {batch}/{run}/{name}\n")
    manifest = root / "checkpoints.sha256"
    manifest.write_text("".join(lines), encoding="utf-8")
    return runs, manifest


@pytest.fixture
def archive(tmp_path):
    return _archive(tmp_path / "archive")


LIMIT = 4 * tarfile.RECORDSIZE  # the 24 small files need two assets


def _release(tmp_path, runs, manifest, tag="checkpoints-v1"):
    out = tmp_path / "release" / tag
    checkpoints.pack(runs, out, manifest, LIMIT)
    return out


def _fetch(tmp_path, manifest, tag="checkpoints-v1"):
    out = tmp_path / "fetched"
    checkpoints.fetch(tag, out, (tmp_path / "release").as_uri(), manifest)
    return out


def test_pack_writes_assets_under_the_limit_that_hold_the_listed_files(archive, tmp_path):
    runs, manifest = archive
    listed = checkpoints.read_sums(manifest.read_text())
    out = _release(tmp_path, runs, manifest)
    sums = checkpoints.read_sums((out / "SHA256SUMS").read_text())
    assert list(sums) == ["checkpoints-1.tar", "checkpoints-2.tar"]
    members = []
    for name, digest in sums.items():
        assert checkpoints.sha256(out / name) == digest
        assert (out / name).stat().st_size <= LIMIT
        with tarfile.open(out / name) as tar:
            for member in tar:
                members.append(member.name)
                assert tar.extractfile(member).read() == (runs / member.name).read_bytes()
    assert members == list(listed)
    assert sorted(p.name for p in out.iterdir()) == ["SHA256SUMS", *sums]


def test_pack_gives_the_same_assets_twice(archive, tmp_path):
    runs, manifest = archive
    first = _release(tmp_path, runs, manifest, "one")
    second = _release(tmp_path, runs, manifest, "two")
    assert (first / "SHA256SUMS").read_bytes() == (second / "SHA256SUMS").read_bytes()


def test_pack_refuses_a_missing_file_and_writes_nothing(archive, tmp_path):
    runs, manifest = archive
    (runs / "m3-final-b" / "y-s1" / "best.pt").unlink()
    with pytest.raises(checkpoints.Mismatch, match="missing: m3-final-b/y-s1/best.pt"):
        checkpoints.pack(runs, tmp_path / "out", manifest, LIMIT)
    assert not (tmp_path / "out").exists()


def test_pack_refuses_a_file_whose_sha256_differs_and_writes_nothing(archive, tmp_path):
    runs, manifest = archive
    path = runs / "m3-final-a" / "x-s2" / "summary.json"
    path.write_bytes(path.read_bytes()[:-1] + b"!")
    with pytest.raises(checkpoints.Mismatch, match="differs: m3-final-a/x-s2/summary.json"):
        checkpoints.pack(runs, tmp_path / "out", manifest, LIMIT)
    assert not (tmp_path / "out").exists()


def test_the_command_checks_the_committed_list_and_exits_with_1(archive, tmp_path, capsys):
    runs, _ = archive
    assert checkpoints.main(["pack", str(runs), str(tmp_path / "out")]) == 1
    err = capsys.readouterr().err
    assert "refused: 892 of 892 files" in err and "missing: m3-final-steam/" in err
    assert not (tmp_path / "out").exists()


def test_fetch_unpacks_every_listed_file(archive, tmp_path):
    runs, manifest = archive
    _release(tmp_path, runs, manifest)
    out = _fetch(tmp_path, manifest)
    listed = checkpoints.read_sums(manifest.read_text())
    found = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert found == sorted(listed)
    assert all((out / p).read_bytes() == (runs / p).read_bytes() for p in listed)


def test_fetch_refuses_an_asset_that_differs_from_the_releases_sums(archive, tmp_path):
    runs, manifest = archive
    out = _release(tmp_path, runs, manifest)
    asset = out / "checkpoints-2.tar"
    data = bytearray(asset.read_bytes())
    data[600] ^= 0x01
    asset.write_bytes(bytes(data))
    with pytest.raises(checkpoints.Mismatch, match="checkpoints-2.tar: SHA-256 differs"):
        _fetch(tmp_path, manifest)


def test_fetch_refuses_a_file_that_differs_from_the_manifest(archive, tmp_path):
    """A release packed from another file, with SHA256SUMS to match: only the manifest can
    tell."""
    runs, manifest = archive
    other = tmp_path / "other"
    shutil.copytree(runs.parent, other)
    path = "m3-final-b/x-s1/best.pt"
    (other / "runs" / path).write_bytes(b"other weights")
    text = manifest.read_text().replace(
        checkpoints.read_sums(manifest.read_text())[path],
        hashlib.sha256(b"other weights").hexdigest(),
    )
    (other / "checkpoints.sha256").write_text(text)
    _release(tmp_path, other / "runs", other / "checkpoints.sha256")
    with pytest.raises(checkpoints.Mismatch, match=f"SHA-256 differs: {path}"):
        _fetch(tmp_path, manifest)


def test_fetch_refuses_a_release_without_a_listed_file(archive, tmp_path):
    runs, manifest = archive
    short = tmp_path / "short.sha256"
    short.write_text("".join(manifest.read_text().splitlines(keepends=True)[:-1]))
    _release(tmp_path, runs, short)
    with pytest.raises(checkpoints.Mismatch, match="1 of 24 files missing.*\n.*y-s1/summary"):
        _fetch(tmp_path, manifest)


def test_fetch_refuses_a_file_the_manifest_does_not_list(archive, tmp_path):
    runs, manifest = archive
    longer = tmp_path / "longer.sha256"
    extra = runs / "m3-final-a" / "x-s1" / "test_ranks.npz"
    digest = checkpoints.sha256(extra)
    longer.write_text(manifest.read_text() + f"{digest}  m3-final-a/x-s1/test_ranks.npz\n")
    _release(tmp_path, runs, longer)
    with pytest.raises(checkpoints.Mismatch, match="test_ranks.npz is not a listed file"):
        _fetch(tmp_path, manifest)


# The committed manifest (D091)

MANIFEST = checkpoints.read_sums(checkpoints.MANIFEST.read_text(encoding="utf-8"))


def test_the_manifest_lists_the_four_files_of_every_m3_final_run():
    runs = []
    for dataset in ("ml-1m", "video-games", "steam"):
        path = ROOT / "results" / "volume-g2f1edjgjj" / f"m3-final-{dataset}.csv"
        with path.open(encoding="utf-8") as f:
            runs += [f"{r['batch']}/{r['run_id']}" for r in csv.DictReader(f)]
    assert len(runs) == 223
    assert sorted(MANIFEST) == sorted(f"{run}/{name}" for run in runs for name in RUN_FILES)


def test_the_manifest_gives_each_rq4_checkpoint_the_hash_of_its_training_record():
    """`checkpoint_hash` in reproduction.csv is the first 16 hex digits of the SHA-256 of the
    best.pt that RQ4 loaded (D084)."""
    with (ROOT / "results" / "rq4" / "reproduction.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 84
    for r in rows:
        digest = MANIFEST[f"m3-final-{r['dataset']}/{r['run_id']}/best.pt"]
        assert digest[:16] == r["checkpoint_hash"], r["run_id"]
