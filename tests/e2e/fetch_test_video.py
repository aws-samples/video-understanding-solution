# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Download the public test video used by the end-to-end and agentic tests, unless it is already present.

Video: "Sintel" trailer (480p, 52 s) by the Blender Foundation, https://durian.blender.org
License: Creative Commons Attribution 3.0 (https://creativecommons.org/licenses/by/3.0/)
(c) copyright Blender Foundation | durian.blender.org

The video is never committed. It is cached in tests/e2e/.cache/ (git-ignored) or in $VUS_TEST_VIDEO_DIR.

Usage: python tests/e2e/fetch_test_video.py   -> prints the local path
"""
import hashlib
import os
import pathlib
import sys
import urllib.request

URL = "https://download.blender.org/durian/trailer/sintel_trailer-480p.mp4"
FILE_NAME = "sintel_trailer-480p.mp4"
SIZE = 4372373
SHA256 = "b670602fa00934ca27c4351bb0efe7ea7a07fae57284e44226025eeed7c51254"
ATTRIBUTION = "Sintel trailer (c) Blender Foundation | durian.blender.org, CC BY 3.0"


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_valid(path):
    return path.is_file() and path.stat().st_size == SIZE and _sha256(path) == SHA256


def fetch(cache_dir=None):
    """Return the path of a verified local copy of the test video, downloading it if needed."""
    cache = pathlib.Path(cache_dir or os.environ.get("VUS_TEST_VIDEO_DIR") or pathlib.Path(__file__).parent / ".cache")
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / FILE_NAME
    if _is_valid(target):
        return target
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(URL, timeout=120) as response, open(partial, "wb") as out:  # nosec B310 - fixed https URL
        while block := response.read(1 << 20):
            out.write(block)
    if not _is_valid(partial):
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file from {URL} does not match the expected size and SHA-256")
    partial.replace(target)
    return target


if __name__ == "__main__":
    path = fetch(sys.argv[1] if len(sys.argv) > 1 else None)
    print(path)
