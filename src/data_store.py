"""Downloads the data folder from the private data repo."""

import tarfile
import tempfile
from pathlib import Path

import requests

from src.races import DATA_DIR

REPO = "OhKazakh/formula-analyst-data"
API = f"https://api.github.com/repos/{REPO}"
TIMEOUT = (10, 120)


def _get(path: str, token: str, accept: str, **kwargs) -> requests.Response:
    reply = requests.get(
        f"{API}/{path}",
        headers={"Authorization": f"Bearer {token}", "Accept": accept},
        timeout=TIMEOUT,
        **kwargs,
    )
    reply.raise_for_status()
    return reply


def sync(token: str, data_dir: Path = DATA_DIR) -> bool:
    """Replace data_dir with the data repo's latest commit; False when it already holds it."""
    sha_file = data_dir.with_name(data_dir.name + ".sha")
    sha = _get("commits/main", token, "application/vnd.github.sha").text.strip()
    if data_dir.exists() and sha_file.exists() and sha_file.read_text() == sha:
        return False
    # The scratch folder sits beside data_dir so the renames stay on one filesystem.
    with (
        tempfile.TemporaryDirectory(dir=data_dir.parent) as scratch,
        tempfile.TemporaryFile() as archive,
    ):
        with _get(f"tarball/{sha}", token, "application/vnd.github+json", stream=True) as reply:
            for chunk in reply.iter_content(1 << 20):
                archive.write(chunk)
        archive.seek(0)
        with tarfile.open(fileobj=archive, mode="r:gz") as tar:
            tar.extractall(scratch, filter="data")
        (extracted,) = Path(scratch).iterdir()
        if data_dir.exists():
            data_dir.rename(Path(scratch, "previous"))
        extracted.rename(data_dir)
    sha_file.write_text(sha)
    return True
