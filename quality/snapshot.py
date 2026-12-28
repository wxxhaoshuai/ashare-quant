"""Keep the exact database used by the historical experiment across later updates."""

import os
from shutil import copyfile

from growth.design import load
from ingest import sha
from quality import LOCK, OUT
from reconcile import checked
from surprise import DB
from surprise.build import RECORD
from surprise.database import connect

ARCHIVE = OUT / "source"
SAVED_RECORD = ARCHIVE / "snapshot.json"
SAVED_DB = ARCHIVE / "earnings.sqlite3"


def record_path():
    """Use a verifiable previous edition after a newer archive has been published."""
    expected = load(LOCK)["source"]
    if RECORD.is_file() and sha(RECORD) == expected:
        return RECORD
    checked(
        SAVED_RECORD.is_file() and sha(SAVED_RECORD) == expected, "找不到锁定的公告快照"
    )
    return SAVED_RECORD


def database_path():
    record = record_path()
    path = DB if record == RECORD else SAVED_DB
    checked(
        path.is_file() and sha(path) == load(record)["db_sha256"],
        "源库与第五阶段记录不符",
    )
    return path


def freeze_source():
    """Never replace an existing archive. Publish only byte-identical files."""
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for path, dest in ((database_path(), SAVED_DB), (record_path(), SAVED_RECORD)):
        expected = sha(path)
        if not dest.exists():
            tmp = dest.with_suffix(f".{os.getpid()}.tmp")
            try:
                copyfile(path, tmp)
                checked(sha(tmp) == expected, "源库正在更新，稍后重试")
                os.link(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)
        checked(sha(dest) == expected, "锁定的历史快照内容有变化")


def archived():
    return connect(database_path())
