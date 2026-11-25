"""Stable identities for local tensor caches; no model execution."""
import hashlib
import json
import zipfile
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def dataset_identity(path):
    with zipfile.ZipFile(path) as archive:
        records = sorted((Path(e.filename).name, e.CRC, e.file_size) for e in archive.infolist()
                         if e.filename.lower().endswith(('.jpg', '.jpeg', '.png')))
    if len({r[0] for r in records}) != len(records):
        raise ValueError('Ambiguous image basenames')
    return {'image_count': len(records), 'directory_sha256': digest(records)}
