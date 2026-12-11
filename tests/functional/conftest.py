# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Functional tests run the Lambda and analyzer code against a real PostgreSQL + pgvector in Docker.

The image matches the Aurora PostgreSQL major version used by the stack (15). Tests are skipped when
Docker is not available, so the unit suite still runs anywhere.
"""
import shutil
import subprocess
import time
import uuid

import psycopg2
import pytest

from tests.conftest import FAKE_DB_PASSWORD, FAKE_DB_USER

IMAGE = "pgvector/pgvector:pg15"
USER, PASSWORD, DATABASE = FAKE_DB_USER, FAKE_DB_PASSWORD, "videos"  # the fake secret in tests/conftest.py


def _docker(*args, check=True):
    return subprocess.run(["docker", *args], check=check, capture_output=True, text=True)


@pytest.fixture(scope="session")
def postgres():
    if shutil.which("docker") is None or _docker("info", check=False).returncode != 0:
        pytest.skip("Docker is not available")
    name = f"vus-functional-{uuid.uuid4().hex[:8]}"
    _docker(
        "run", "-d", "--rm", "--name", name,
        "-e", f"POSTGRES_USER={USER}", "-e", f"POSTGRES_PASSWORD={PASSWORD}", "-e", f"POSTGRES_DB={DATABASE}",
        "-p", "127.0.0.1::5432", IMAGE,
    )
    try:
        port = int(_docker("port", name, "5432/tcp").stdout.strip().rsplit(":", 1)[1])
        deadline = time.time() + 60
        while True:
            try:
                psycopg2.connect(host="127.0.0.1", port=port, user=USER, password=PASSWORD, dbname=DATABASE).close()
                break
            except psycopg2.OperationalError:
                if time.time() > deadline:
                    raise
                time.sleep(0.5)
        yield {"host": "127.0.0.1", "port": port}
    finally:
        _docker("rm", "-f", name, check=False)


@pytest.fixture
def sql(postgres):
    """Run a query on the test database and return all rows."""
    def run(query, params=None):
        conn = psycopg2.connect(host=postgres["host"], port=postgres["port"], user=USER, password=PASSWORD, dbname=DATABASE)
        try:
            with conn, conn.cursor() as cur:
                cur.execute(query, params)
                return cur.fetchall() if cur.description else None
        finally:
            conn.close()
    return run
