# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The database path end to end: schema setup -> upload record -> analyzer results -> video search."""
import io
import json
from datetime import datetime, timezone
from unittest import mock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from tests.conftest import load_module, set_everywhere
from tests.functional.conftest import DATABASE, PASSWORD, USER

pytestmark = pytest.mark.functional

DIM = 4
TABLES = {"VIDEO_TABLE_NAME": "videos", "ENTITIES_TABLE_NAME": "entities", "CONTENT_TABLE_NAME": "content"}


def real_session(postgres):
    engine = create_engine(f"postgresql+psycopg2://{USER}:{PASSWORD}@{postgres['host']}:{postgres['port']}/{DATABASE}")
    return engine, sessionmaker(bind=engine)()


def run_db_setup(postgres):
    db = load_module(
        "db_setup_lambda/index.py",
        {"DATABASE_NAME": DATABASE, "SECRET_NAME": "db-secret", "EMBEDDING_DIMENSION": str(DIM), "DB_WRITER_ENDPOINT": postgres["host"], **TABLES},
    )
    secrets = mock.MagicMock()
    secrets.get_secret_value.return_value = {"SecretString": json.dumps({"username": USER, "password": PASSWORD})}
    real_connect = db.psycopg2.connect
    with mock.patch.object(db.boto3, "client", return_value=secrets), mock.patch.object(
        db.psycopg2, "connect", side_effect=lambda **kw: real_connect(**{**kw, "port": postgres["port"]})
    ):
        assert db.on_event({"RequestType": "Create"}, None) == {"PhysicalResourceId": "VectorDBDatabaseSetup"}


@pytest.fixture(scope="module")
def schema(postgres):
    """Create the schema with the real db_setup custom resource code."""
    run_db_setup(postgres)
    return postgres


def test_db_setup_can_run_again_on_an_existing_schema(schema, sql):
    sql("TRUNCATE content, entities, videos")
    sql("INSERT INTO videos (name) VALUES ('kept.mp4')")
    run_db_setup(schema)  # e.g. the custom resource is replaced or retried
    assert sql("SELECT name FROM videos") == [("kept.mp4",)]
    sql("TRUNCATE content, entities, videos")


@pytest.fixture
def clean(schema, sql):
    sql("TRUNCATE content, entities, videos")
    return sql


def test_schema_has_tables_vector_columns_and_indexes(schema, sql):
    assert sql("SELECT extname FROM pg_extension WHERE extname = 'vector'") == [("vector",)]
    tables = {r[0] for r in sql("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'")}
    assert {"videos", "entities", "content"} <= tables
    vector_columns = sql(
        "SELECT table_name, column_name, format_type(atttypid, atttypmod) FROM information_schema.columns c "
        "JOIN pg_attribute a ON a.attname = c.column_name AND a.attrelid = c.table_name::regclass "
        "WHERE udt_name = 'vector' ORDER BY table_name"
    )
    assert vector_columns == [("content", "chunk_embedding", f"vector({DIM})"), ("videos", "summary_embedding", f"vector({DIM})")]
    indexes = {r[0] for r in sql("SELECT indexname FROM pg_indexes WHERE tablename = 'videos'")}
    assert {"name_index", "uploaded_at_index", "name_and_uploaded_at_index"} <= indexes


def test_entities_and_content_need_an_existing_video(clean):
    with pytest.raises(Exception, match="foreign key"):
        clean("INSERT INTO entities (name, sentiment, reason, video_name) VALUES ('x', 'N/A', 'N/A', 'missing.mp4')")


@pytest.fixture
def preprocessing(schema):
    module = load_module(
        "preprocessing_lambda/index.py",
        {"DATABASE_NAME": DATABASE, "SECRET_NAME": "db-secret", "CONFIGURATION_PARAMETER_NAME": "cfg",
         "DB_WRITER_ENDPOINT": schema["host"], "EMBEDDING_DIMENSION": str(DIM), "VIDEO_TABLE_NAME": "videos"},
    )
    module.engine, module.session = real_session(schema)
    module.ssm.get_parameter.return_value = {"Parameter": {"Value": json.dumps({"label_detection_enabled": "1", "transcription_enabled": "1"})}}
    yield module
    module.session.close()
    module.engine.dispose()


def test_preprocessing_records_upload_and_reupload_updates_timestamp(preprocessing, clean):
    assert preprocessing.handler({"videoS3Path": "source/team/clip.mp4"}, None)["statusCode"] == 200
    [(name, first)] = clean("SELECT name, uploaded_at FROM videos")
    # The column is "timestamp without time zone" holding UTC (the Aurora session time zone).
    assert name == "team/clip.mp4" and first.tzinfo is None
    assert abs((datetime.now(timezone.utc).replace(tzinfo=None) - first).total_seconds()) < 60

    assert preprocessing.handler({"videoS3Path": "source/team/clip.mp4"}, None)["statusCode"] == 200
    [(_, second)] = clean("SELECT name, uploaded_at FROM videos")
    assert second > first


@pytest.fixture
def analyzer_module(schema):
    from tests.unit.test_main_analyzer import ENV

    module = load_module("main_analyzer/index.py", {**ENV, "EMBEDDING_DIMENSION": str(DIM), "DB_WRITER_ENDPOINT": schema["host"], **TABLES})
    engine, session = real_session(schema)
    yield module, engine, session
    session.close()
    engine.dispose()


def test_analyzing_a_video_again_replaces_its_rows(analyzer_module, preprocessing, clean, monkeypatch):
    module, _, session = analyzer_module
    set_everywhere(monkeypatch, module, "session", session)
    preprocessing.handler({"videoS3Path": "source/again.mp4"}, None)
    preprocessing.handler({"videoS3Path": "source/other.mp4"}, None)

    from tests.unit.test_main_analyzer import make_analyzer

    def analyze(path, entities):
        analyzer = make_analyzer(module, video_name=path, video_path=path)
        analyzer.s3_client = mock.MagicMock()
        analyzer.call_embedding_llm = lambda text: [1.0, 0.0, 0.0, 0.0]
        analyzer.summary = "A summary."
        analyzer.entities = entities
        analyzer.video_script = "0.0:Scene:door\n1.0:Voice:hello\n" * 3
        analyzer.combined_visual_captions = "0.0:A door"
        analyzer.embedding_storage_chunk_size = 20
        analyzer.store()

    analyze("other.mp4", "cat|neutral|N/A\n")
    analyze("again.mp4", "dog|positive|x\nrain|negative|y\n")
    first_chunks = clean("SELECT count(*) FROM content WHERE video_name = 'again.mp4'")[0][0]
    analyze("again.mp4", "dog|mixed|z\n")

    assert clean("SELECT name, sentiment FROM entities WHERE video_name = 'again.mp4'") == [("dog", "mixed")]
    assert clean("SELECT count(*) FROM content WHERE video_name = 'again.mp4'")[0][0] == first_chunks > 1
    # Rows of other videos are left alone.
    assert clean("SELECT name FROM entities WHERE video_name = 'other.mp4'") == [("cat",)]
    assert clean("SELECT count(*) FROM content WHERE video_name = 'other.mp4'")[0][0] == first_chunks


def test_analyzer_results_are_stored_and_found_by_search(analyzer_module, preprocessing, clean, schema, monkeypatch):
    module, engine, session = analyzer_module
    set_everywhere(monkeypatch, module, "session", session)
    preprocessing.handler({"videoS3Path": "source/delivery.mp4"}, None)
    preprocessing.handler({"videoS3Path": "source/kitchen.mp4"}, None)

    from tests.unit.test_main_analyzer import make_analyzer

    vectors = {"A courier delivers food to a door.": [1.0, 0.0, 0.0, 0.0], "A chef cooks pasta.": [0.0, 1.0, 0.0, 0.0]}
    for path, summary in [("delivery.mp4", "A courier delivers food to a door."), ("kitchen.mp4", "A chef cooks pasta.")]:
        analyzer = make_analyzer(module, video_name=path, video_path=path)
        analyzer.s3_client = mock.MagicMock()
        analyzer.call_embedding_llm = lambda text, v=vectors[summary]: v
        analyzer.summary = summary
        analyzer.entities = "courier|positive|Friendly and on time\nfood|neutral|N/A\n"
        analyzer.video_script = "0.0:Scene:door\n1.0:Voice:hello\n" * 3
        analyzer.combined_visual_captions = "0.0:A door"
        analyzer.embedding_storage_chunk_size = 20
        analyzer.store()

    rows = clean("SELECT name, summary, summary_embedding IS NOT NULL FROM videos ORDER BY name")
    assert rows == [("delivery.mp4", "A courier delivers food to a door.", True), ("kitchen.mp4", "A chef cooks pasta.", True)]
    assert clean("SELECT name, sentiment FROM entities WHERE video_name = 'delivery.mp4' ORDER BY name") == [
        ("courier", "positive"),
        ("food", "neutral"),
    ]
    assert clean("SELECT count(*) FROM content WHERE video_name = 'delivery.mp4'")[0][0] > 1

    search = load_module(
        "videos_search/lambda-handler.py",
        {"DB_READER_ENDPOINT": "unused", "DATABASE_NAME": DATABASE, "VIDEO_TABLE_NAME": "videos", "SECRET_NAME": "db-secret",
         "EMBEDDING_MODEL_ID": "embed", "EMBEDDING_DIMENSION": str(DIM), "ACCEPTABLE_EMBEDDING_DISTANCE": "0.5", "DISPLAY_PAGE_SIZE": "1"},
    )
    search.engine, search.session = real_session(schema)

    def query(**params):
        return json.loads(search.handler({"queryStringParameters": {k: str(v) for k, v in params.items()}}, None)["body"])

    assert query(page=0) == {"videos": ["kitchen.mp4"], "pageSize": 1, "nextPage": 1}  # newest first
    assert query(page=1) == {"videos": ["delivery.mp4"], "pageSize": 1}
    assert query(page=0, videoNameContains="deliv") == {"videos": ["delivery.mp4"], "pageSize": 1}
    assert query(page=0, videoNameContains="x'; DROP TABLE videos;--") == {"videos": [], "pageSize": 1}
    assert query(page=0, uploadedBetween="2000-01-01T00:00:00.000Z|2000-01-02T00:00:00.000Z") == {"videos": [], "pageSize": 1}
    assert query(page=0, uploadedBetween="2000-01-01T00:00:00.000Z|2999-01-01T00:00:00.000Z")["videos"] == ["kitchen.mp4"]

    search.bedrock.invoke_model.return_value = {"body": io.BytesIO(json.dumps({"embeddings": [[0.9, 0.1, 0.0, 0.0]]}).encode())}
    assert query(page=0, about="food delivery") == {"videos": ["delivery.mp4"], "pageSize": 1}
    search.session.close()
    search.engine.dispose()
