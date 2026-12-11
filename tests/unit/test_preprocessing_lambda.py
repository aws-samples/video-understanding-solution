# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

import json
from unittest import mock

import pytest

from tests.conftest import FAKE_DB_PASSWORD, FAKE_DB_USER, load_module

ENV = {
    "DATABASE_NAME": "videos",
    "VIDEO_TABLE_NAME": "videos",
    "SECRET_NAME": "db-secret",
    "CONFIGURATION_PARAMETER_NAME": "vus-config",
    "DB_WRITER_ENDPOINT": "writer.example.internal",
    "EMBEDDING_DIMENSION": "1024",
}


@pytest.fixture
def mod():
    module = load_module("preprocessing_lambda/index.py", ENV)
    module.session = mock.MagicMock()
    module.ssm.get_parameter.return_value = {
        "Parameter": {"Value": json.dumps({"label_detection_enabled": "1", "transcription_enabled": "0"})}
    }
    return module


def test_reads_db_credentials_from_the_secret_for_each_new_connection(mod):
    """A warm Lambda must pick up a rotated password, so the secret is read per connection, not at import."""
    secrets = mod._factory.clients["secretsmanager"]
    assert "writer.example.internal:5432/videos" in str(mod.engine.url)
    assert mod.engine.url.drivername == "postgresql+psycopg2"
    assert mod.engine.url.password is None
    secrets.get_secret_value.assert_not_called()

    cparams = {}
    mod.use_current_credentials(None, None, [], cparams)
    assert cparams == {"user": FAKE_DB_USER, "password": FAKE_DB_PASSWORD}
    secrets.get_secret_value.assert_called_once_with(SecretId="db-secret")

    secrets.get_secret_value.return_value = {"SecretString": json.dumps({"username": FAKE_DB_USER, "password": "rotated"})}
    mod.use_current_credentials(None, None, [], cparams)
    assert cparams["password"] == "rotated"


@pytest.mark.parametrize("key", ["source/a.mp4", "source/b.MP4", "source/c.mov", "source/d.MOV"])
def test_accepts_supported_extensions_and_returns_config(mod, key):
    result = mod.handler({"videoS3Path": key}, None)

    assert result["statusCode"] == 200
    assert result["body"] == {
        "preprocessing": "success",
        "label_detection_enabled": "1",
        "transcription_enabled": "0",
    }
    mod.ssm.get_parameter.assert_called_once_with(Name="vus-config")
    params = mod.session.execute.call_args.args[1]
    assert params["name"] == key.split("/", 1)[1]
    assert params["uploaded_at"].tzinfo is not None
    # session.begin() commits at the end of its block; an extra commit inside it would leave the
    # context manager unable to finish its own transaction.
    mod.session.begin.assert_called_once_with()
    mod.session.begin.return_value.__exit__.assert_called_once()
    mod.session.commit.assert_not_called()


def test_keeps_subfolders_below_the_raw_folder_in_the_video_name(mod):
    mod.handler({"videoS3Path": "source/team/2024/clip.mp4"}, None)
    assert mod.session.execute.call_args.args[1]["name"] == "team/2024/clip.mp4"


@pytest.mark.parametrize("key", ["source/a.avi", "source/b.mkv", "source/c.Mp4", "source/noext"])
def test_rejects_unsupported_extensions_without_touching_db(mod, key):
    result = mod.handler({"videoS3Path": key}, None)

    assert result["statusCode"] == 400
    assert "Unsupported video file extension" in json.loads(result["body"])["preprocessing"]
    mod.session.execute.assert_not_called()
    mod.ssm.get_parameter.assert_not_called()


def test_upsert_statement_updates_uploaded_at_on_conflict(mod):
    mod.handler({"videoS3Path": "source/a.mp4"}, None)
    stmt = mod.session.execute.call_args.args[0]
    sql = str(stmt.compile(dialect=mod.engine.dialect))
    assert "INSERT INTO videos" in sql
    assert "ON CONFLICT ON CONSTRAINT videos_pkey DO UPDATE SET uploaded_at" in sql
