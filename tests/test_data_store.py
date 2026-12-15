import io
import shutil
import tarfile

import pytest
import requests

from src import data_store

SHA = "a" * 40


def archive(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, text in files.items():
            body = text.encode()
            info = tarfile.TarInfo(f"OhKazakh-formula-analyst-data-aaaaaaa/{name}")
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    return buffer.getvalue()


class Reply:
    def __init__(self, body: bytes):
        self.body = body
        self.text = body.decode(errors="replace")

    def raise_for_status(self):
        pass

    def iter_content(self, size):
        yield self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


@pytest.fixture
def github(monkeypatch):
    """The data repo: the commit it is at, its files, and the paths asked for."""
    repo = {"files": {"2026/results.parquet": "new"}, "asked": [], "down": False}

    def get(url, headers, timeout, **kwargs):
        path = url.removeprefix(data_store.API + "/")
        repo["asked"].append(path)
        assert headers["Authorization"] == "Bearer secret"
        if path.startswith("tarball/") and repo["down"]:
            raise requests.ConnectionError("down")
        return Reply(SHA.encode() if path == "commits/main" else archive(repo["files"]))

    monkeypatch.setattr(data_store.requests, "get", get)
    return repo


def test_downloads_the_data_when_there_is_none(tmp_path, github):
    data = tmp_path / "data"

    assert data_store.sync("secret", data) is True

    assert (data / "2026" / "results.parquet").read_text() == "new"
    assert (tmp_path / "data.sha").read_text() == SHA


def test_does_not_download_again_while_the_commit_is_unchanged(tmp_path, github):
    data = tmp_path / "data"
    data_store.sync("secret", data)

    assert data_store.sync("secret", data) is False
    assert github["asked"] == ["commits/main", f"tarball/{SHA}", "commits/main"]


def test_downloads_again_when_the_data_folder_has_been_deleted(tmp_path, github):
    data = tmp_path / "data"
    data_store.sync("secret", data)
    shutil.rmtree(data)

    assert data_store.sync("secret", data) is True
    assert (data / "2026" / "results.parquet").exists()


def test_replaces_the_old_data_and_leaves_no_scratch_folder(tmp_path, github):
    data = tmp_path / "data"
    data.mkdir()
    (data / "old.txt").write_text("old")

    data_store.sync("secret", data)

    assert not (data / "old.txt").exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["data", "data.sha"]


def test_a_failed_download_keeps_the_data_on_disk(tmp_path, github):
    data = tmp_path / "data"
    data.mkdir()
    (data / "old.txt").write_text("old")
    github["down"] = True

    with pytest.raises(requests.ConnectionError):
        data_store.sync("secret", data)

    assert (data / "old.txt").read_text() == "old"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["data"]
