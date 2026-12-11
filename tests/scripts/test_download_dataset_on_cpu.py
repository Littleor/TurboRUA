import hashlib
import json
import os
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from repository import REPO

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="scripts/install/common.sh targets Linux")
SCRIPT = REPO / "scripts" / "download_dataset.sh"


def _make_stub_repo(repo_dir: Path) -> None:
    """Create a minimal TurboRUA-Data-shaped fixture with SHA256SUMS, a tar shard, and restore_dataset.py."""
    (repo_dir / "data" / "teacher_sampling").mkdir(parents=True)
    (repo_dir / "media").mkdir(parents=True)

    image_bytes = b"\x89PNG\r\n\x1a\nfake-png-payload"
    image_sha = hashlib.sha256(image_bytes).hexdigest()
    image_rel = f"media/{image_sha}.png"
    tmp_png = repo_dir / f"{image_sha}.png"
    tmp_png.write_bytes(image_bytes)
    shard_rel = "media/part-00000.tar"
    with tarfile.open(repo_dir / shard_rel, "w") as tf:
        tf.add(tmp_png, arcname=image_rel)
    tmp_png.unlink()

    (repo_dir / "media_manifest.jsonl").write_text(
        json.dumps({"path": image_rel, "sha256": image_sha, "bytes": len(image_bytes), "shard": shard_rel}) + "\n"
    )
    (repo_dir / "dataset.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "TurboRUA-Data",
                "configs": {"teacher_sampling": {"split": "train", "rows": 1}},
                "shared_media": {"unique_images": 1, "bytes": len(image_bytes)},
            }
        )
    )
    (repo_dir / "data" / "teacher_sampling" / "train.jsonl").write_text('{"sample_id": "t-1"}\n')
    (repo_dir / "restore_dataset.py").write_text(
        "import hashlib, json, sys, tarfile\n"
        "from pathlib import Path\n"
        "root = Path(sys.argv[1]).resolve()\n"
        "for line in (root / 'SHA256SUMS').read_text().splitlines():\n"
        "    sha, rel = line.split('  ', 1)\n"
        "    assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == sha, rel\n"
        "for archive in sorted((root / 'media').glob('*.tar')):\n"
        "    with tarfile.open(archive) as tf:\n"
        "        for m in tf:\n"
        "            (root / m.name).write_bytes(tf.extractfile(m).read())\n"
    )

    checksums = []
    for rel in [
        "data/teacher_sampling/train.jsonl",
        "dataset.json",
        shard_rel,
        "media_manifest.jsonl",
        "restore_dataset.py",
    ]:
        sha = hashlib.sha256((repo_dir / rel).read_bytes()).hexdigest()
        checksums.append(f"{sha}  {rel}")
    (repo_dir / "SHA256SUMS").write_text("\n".join(checksums) + "\n")


def _write_executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def test_download_dataset_fetches_restores_and_skips_repeat_runs(tmp_path):
    fixture = tmp_path / "hub_fixture"
    _make_stub_repo(fixture)

    work_dir = tmp_path / "work"
    bin_dir = work_dir / "bin"
    verl_bin = work_dir / "envs" / "verl" / "bin"
    bin_dir.mkdir(parents=True)
    verl_bin.mkdir(parents=True)
    calls_log = tmp_path / "calls.log"

    # Match the pinned UV_VERSION from scripts/install/versions.env so install_uv does not hit the network
    versions = (REPO / "scripts" / "install" / "versions.env").read_text()
    uv_version = next(line.split("=", 1)[1] for line in versions.splitlines() if line.startswith("UV_VERSION="))
    _write_executable(bin_dir / "uv", f"#!/usr/bin/env bash\necho \"uv {uv_version}\"\n")
    _write_executable(
        bin_dir / "uvx",
        f"""#!/usr/bin/env bash
echo "uvx $*" >> "{calls_log}"
while [ "$#" -gt 1 ]; do
  [ "$1" != --local-dir ] || dest=$2
  shift
done
mkdir -p "$dest"
cp -a "{fixture}/." "$dest/"
""",
    )
    os.symlink(sys.executable, verl_bin / "python")

    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path / "home"),
        "WORK_DIR": str(work_dir),
    }

    first = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, check=True)
    data_dir = work_dir / "datasets" / "TurboRUA-Data"
    assert "Dataset ready at" in first.stdout
    assert (data_dir / ".turborua_dataset").is_file()
    assert len(list((data_dir / "media").glob("*.png"))) == 1
    first_calls = calls_log.read_text().splitlines()
    assert len(first_calls) == 1
    assert "--repo-type dataset 336labs/TurboRUA-Data" in first_calls[0]

    # Second run sees a matching record and exits without calling uvx/hf again
    subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, check=True)
    assert len(calls_log.read_text().splitlines()) == 1
