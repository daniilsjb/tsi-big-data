import hashlib

from aml.dataset import sha256


def test_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "file.bin"
    path.write_bytes(b"x" * (3 << 20))

    assert sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
