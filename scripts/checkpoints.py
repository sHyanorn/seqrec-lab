"""Checkpoints of the M3 final runs as release assets (D091).

Every file is checked against results/checkpoints.sha256: `pack` checks the archived run
directories before it writes the assets and their SHA256SUMS, and `fetch` checks each
downloaded asset against the release's SHA256SUMS and each unpacked file against the list.
Standard library only, so any Python 3 runs it:

    python scripts/checkpoints.py pack <archive>/runs <assets>
    python scripts/checkpoints.py fetch checkpoints-v1 checkpoints
"""

import argparse
import hashlib
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "results" / "checkpoints.sha256"
RELEASES = "https://github.com/sHyanorn/seqrec-lab/releases/download"
ASSET_LIMIT = 2**31 - 1  # GitHub takes release assets under 2 GiB
SUMS = "SHA256SUMS"
CHUNK = 1 << 20


class Mismatch(ValueError):
    """A file is missing, unlisted, or its SHA-256 differs from its list."""


def read_sums(text):
    """{path: SHA-256} from lines `<sha256>  <path>`, in their order."""
    return {path: digest for digest, path in (line.split("  ", 1) for line in text.splitlines())}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def check(runs_dir, manifest):
    """Raise, naming every listed file that is missing under `runs_dir` or differs."""
    bad = []
    for path, digest in manifest.items():
        file = runs_dir / path
        if not file.is_file():
            bad.append(f"missing: {path}")
        elif sha256(file) != digest:
            bad.append(f"SHA-256 differs: {path}")
    if bad:
        raise Mismatch(f"{len(bad)} of {len(manifest)} files:\n" + "\n".join(bad))


def _round_up(n, unit):
    return -(-n // unit) * unit


def pack(runs_dir, out_dir, manifest_path=MANIFEST, limit=ASSET_LIMIT):
    """Check every listed file, then write it to tar assets of at most `limit` bytes, filled
    in list order, and their SHA256SUMS. Returns the number of files in each asset."""
    manifest = read_sums(manifest_path.read_text(encoding="utf-8"))
    check(runs_dir, manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty")
    groups, used = [[]], 0
    for path in manifest:
        size = (runs_dir / path).stat().st_size
        member = tarfile.BLOCKSIZE + _round_up(size, tarfile.BLOCKSIZE)  # header and data
        # A ustar file ends with two empty blocks and is padded to whole records.
        if (
            groups[-1]
            and _round_up(used + member + 2 * tarfile.BLOCKSIZE, tarfile.RECORDSIZE) > limit
        ):
            groups.append([])
            used = 0
        groups[-1].append((path, size))
        used += member
    files = {}
    for i, group in enumerate(groups, start=1):
        name = f"checkpoints-{i}.tar"
        with tarfile.open(out_dir / name, "w", format=tarfile.USTAR_FORMAT) as tar:
            for path, size in group:
                # TarInfo's defaults fix owner, mode and time: the same bytes on every machine.
                info = tarfile.TarInfo(path)
                info.size = size
                with open(runs_dir / path, "rb") as f:
                    tar.addfile(info, f)
        files[name] = len(group)
    with open(out_dir / SUMS, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{sha256(out_dir / name)}  {name}\n" for name in files)
    return files


def _unpack(asset, name, out_dir, manifest, found):
    """Write each member of a checked asset to `out_dir`, checking it against the list."""
    with tarfile.open(asset, "r:") as tar:
        for member in tar:
            path = member.name
            if path not in manifest or path in found or not member.isfile():
                raise Mismatch(f"{name}: {path} is not a listed file")
            target = out_dir / path
            target.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with tar.extractfile(member) as src, open(target, "wb") as dst:
                for block in iter(lambda: src.read(CHUNK), b""):
                    h.update(block)
                    dst.write(block)
            if h.hexdigest() != manifest[path]:
                target.unlink()
                raise Mismatch(f"SHA-256 differs: {path}")
            found.add(path)


def fetch(tag, out_dir, base=RELEASES, manifest_path=MANIFEST):
    """Download the assets that the release's SHA256SUMS lists, check each one, and unpack
    every listed file into `out_dir` as <batch>/<run>/<file>."""
    manifest = read_sums(manifest_path.read_text(encoding="utf-8"))
    url = f"{base}/{tag}"
    with urllib.request.urlopen(f"{url}/{SUMS}") as response:
        assets = read_sums(response.read().decode("utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    found = set()
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        asset = Path(tmp) / "asset.tar"  # one at a time: the disk holds one asset beside the runs
        for name, digest in assets.items():
            print(f"[checkpoints] {name}", flush=True)
            with urllib.request.urlopen(f"{url}/{name}") as response, open(asset, "wb") as f:
                shutil.copyfileobj(response, f, CHUNK)
            if sha256(asset) != digest:
                raise Mismatch(f"{name}: SHA-256 differs from the release's {SUMS}")
            _unpack(asset, name, out_dir, manifest, found)
    missing = [path for path in manifest if path not in found]
    if missing:
        raise Mismatch(
            f"{len(missing)} of {len(manifest)} files missing from {tag}:\n" + "\n".join(missing)
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack", help="check the archived runs and write the release assets")
    p.add_argument("runs_dir", type=Path, help="the archive's runs/ directory")
    p.add_argument("out_dir", type=Path, help="a new or empty directory for the assets")
    f = sub.add_parser("fetch", help="download a release's assets, check them and unpack them")
    f.add_argument("tag", help="the release tag, e.g. checkpoints-v1")
    f.add_argument("out_dir", type=Path, help="where the run directories go")
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch":
            fetch(args.tag, args.out_dir)
            print(f"[checkpoints] {args.out_dir}: every file of {MANIFEST.name} checked")
            return 0
        for name, n in pack(args.runs_dir, args.out_dir).items():
            size = (args.out_dir / name).stat().st_size
            print(f"[checkpoints] {name}: {n} files, {size} bytes")
    except Mismatch as e:
        print(f"[checkpoints] refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
