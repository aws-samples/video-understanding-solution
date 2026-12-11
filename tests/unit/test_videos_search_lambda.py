# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

import io
import json
from collections import namedtuple
from unittest import mock

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Query

from tests.conftest import FAKE_DB_PASSWORD, FAKE_DB_USER, load_module

ENV = {
    "DB_READER_ENDPOINT": "reader.example.internal",
    "DATABASE_NAME": "videos",
    "VIDEO_TABLE_NAME": "videos",
    "SECRET_NAME": "db-secret",
    "EMBEDDING_MODEL_ID": "cohere.embed-multilingual-v3",
    "EMBEDDING_DIMENSION": "4",
    "ACCEPTABLE_EMBEDDING_DISTANCE": "0.5",
    "DISPLAY_PAGE_SIZE": "2",
}

Row = namedtuple("Row", "name")


@pytest.fixture
def mod():
    return load_module("videos_search/lambda-handler.py", ENV)


@pytest.fixture
def captured(monkeypatch):
    """Capture the query the handler runs instead of hitting Aurora."""
    state = {"rows": [], "query": None}

    def fake_all(self):
        state["query"] = self
        return state["rows"]

    monkeypatch.setattr(Query, "all", fake_all)
    return state


def compiled(query):
    stmt = query.statement
    return str(stmt.compile(dialect=postgresql.dialect())), query._params


def embedding_response(vector):
    return {"body": io.BytesIO(json.dumps({"embeddings": [vector]}).encode())}


def event(**params):
    return {"queryStringParameters": {k: str(v) for k, v in params.items()}}


def test_uses_reader_endpoint_and_psycopg2(mod):
    assert mod.engine.url.host == "reader.example.internal"
    assert mod.engine.url.drivername == "postgresql+psycopg2"


def test_bedrock_client_does_not_retry_on_top_of_the_handler(mod):
    """The handler's own retries must fit in API Gateway's 29 s, so the client makes one attempt with short timeouts."""
    kwargs = mod._factory.client_kwargs["bedrock-runtime"]
    config = kwargs["config"]
    # total_max_attempts counts the first call; max_attempts would still allow one retry.
    assert config.retries == {"total_max_attempts": 1}
    assert 3 * (config.connect_timeout + config.read_timeout) + 2 + 4 < 29


def test_reads_db_credentials_from_the_secret_for_each_new_connection(mod):
    """The API calls a provisioned alias that stays warm, so a rotated password must be picked up."""
    secrets = mod._factory.clients["secretsmanager"]
    assert mod.engine.url.password is None
    cparams = {}
    mod.use_current_credentials(None, None, [], cparams)
    assert cparams == {"user": FAKE_DB_USER, "password": FAKE_DB_PASSWORD}
    secrets.get_secret_value.return_value = {"SecretString": json.dumps({"username": FAKE_DB_USER, "password": "rotated"})}
    mod.use_current_credentials(None, None, [], cparams)
    assert cparams["password"] == "rotated"
    assert secrets.get_secret_value.call_count == 2


def test_first_page_without_filters_orders_by_upload_time(mod, captured):
    captured["rows"] = [Row("a.mp4"), Row("b.mp4")]
    response = mod.handler(event(page=0), None)

    assert response["statusCode"] == 200
    assert response["headers"]["Access-Control-Allow-Origin"] == "*"
    assert json.loads(response["body"]) == {"videos": ["a.mp4", "b.mp4"], "pageSize": 2}
    sql, _ = compiled(captured["query"])
    assert "ORDER BY videos.uploaded_at DESC" in sql
    assert "WHERE" not in sql
    assert "LIMIT" in sql and "OFFSET" in sql


def test_returns_next_page_when_one_extra_row_comes_back(mod, captured):
    captured["rows"] = [Row("a"), Row("b"), Row("c")]
    body = json.loads(mod.handler(event(page=1), None)["body"])

    assert body == {"videos": ["a", "b"], "pageSize": 2, "nextPage": 2}
    q = captured["query"]
    assert q._offset_clause.value == 2 and q._limit_clause.value == 3


def test_name_filter_is_a_bound_like_parameter(mod, captured):
    # API Gateway hands the handler values that are already URL-decoded.
    mod.handler(event(page=0, videoNameContains="door dash"), None)
    sql, params = compiled(captured["query"])

    assert "videos.name LIKE %(name)s" in sql
    assert params == {"name": "%door dash%"}


@pytest.mark.parametrize("name", ["Q&A", "a+b"])
def test_name_filter_is_not_decoded_a_second_time(mod, captured, name):
    # "100%25" is covered below: it stays "100%25", with its % made literal.
    mod.handler(event(page=0, videoNameContains=name), None)
    _, params = compiled(captured["query"])
    assert params == {"name": f"%{name}%"}


@pytest.mark.parametrize("name, pattern", [
    ("100%", "%100\\%%"),
    ("a_b", "%a\\_b%"),
    ("back\\slash", "%back\\\\slash%"),
    ("100%25", "%100\\%25%"),
])
def test_name_filter_treats_like_wildcards_as_literal_text(mod, captured, name, pattern):
    mod.handler(event(page=0, videoNameContains=name), None)
    sql, params = compiled(captured["query"])
    assert "ESCAPE" in sql
    assert params == {"name": pattern}


def test_failed_query_rolls_the_shared_session_back(mod, monkeypatch):
    """The session outlives one request, so a failed query must not leave it in a failed transaction."""
    def broken_all(self):
        raise RuntimeError("connection dropped")

    monkeypatch.setattr(Query, "all", broken_all)
    rollback = mock.Mock()
    monkeypatch.setattr(mod.session, "rollback", rollback)
    with pytest.raises(RuntimeError, match="connection dropped"):
        mod.handler(event(page=0), None)
    rollback.assert_called_once_with()


def test_name_filter_does_not_allow_sql_injection(mod, captured):
    mod.handler(event(page=0, videoNameContains="x'; DROP TABLE videos;--"), None)
    sql, params = compiled(captured["query"])

    assert "DROP TABLE" not in sql
    assert params["name"] == "%x'; DROP TABLE videos;--%".replace("_", "\\_")


def test_uploaded_between_filter_parses_iso_range(mod, captured):
    mod.handler(event(page=0, uploadedBetween="2024-02-07T16:00:00.000Z|2024-02-15T16:00:00.000Z"), None)
    sql, params = compiled(captured["query"])

    assert "videos.uploaded_at BETWEEN %(start)s" in sql and "AND %(stop)s" in sql
    assert params["start"].isoformat() == "2024-02-07T16:00:00"
    assert params["stop"].isoformat() == "2024-02-15T16:00:00"


def test_uploaded_between_keeps_the_last_millisecond_of_the_end_day(mod, captured):
    """The UI ends a day at 23:59:59.999, so an upload at 23:59:59.500 is inside the range."""
    mod.handler(event(page=0, uploadedBetween="2024-02-07T00:00:00.000Z|2024-02-15T23:59:59.999Z"), None)
    _, params = compiled(captured["query"])
    assert params["stop"].isoformat() == "2024-02-15T23:59:59.999000"


def test_uploaded_between_accepts_an_open_end(mod, captured):
    mod.handler(event(page=0, uploadedBetween="2024-02-07T00:00:00.000Z|9999-12-31T23:59:59.999Z"), None)
    _, params = compiled(captured["query"])
    assert params["stop"].year == 9999


def test_about_filter_uses_query_embedding_and_cosine_distance(mod, captured):
    bedrock = mod._factory.clients["bedrock-runtime"]
    bedrock.invoke_model.return_value = embedding_response([0.1, 0.2, 0.3, 0.4])

    mod.handler(event(page=0, about="people delivering food"), None)

    kwargs = bedrock.invoke_model.call_args.kwargs
    assert kwargs["modelId"] == "cohere.embed-multilingual-v3"
    assert json.loads(kwargs["body"]) == {"texts": ["people delivering food"], "input_type": "search_query"}
    sql, _ = compiled(captured["query"])
    assert "videos.summary_embedding <=> " in sql
    assert sql.index("<=>") < sql.index("ORDER BY")
    assert "ORDER BY videos.summary_embedding <=>" in sql


def test_about_filter_retries_after_bedrock_throttling(mod, captured, monkeypatch):
    bedrock = mod._factory.clients["bedrock-runtime"]
    throttle = bedrock.exceptions.ThrottlingException("slow down")
    bedrock.invoke_model.side_effect = [throttle, embedding_response([0.0, 0.0, 0.0, 1.0])]
    sleep = mock.Mock()
    monkeypatch.setattr(mod.time, "sleep", sleep)

    response = mod.handler(event(page=0, about="anything"), None)

    assert response["statusCode"] == 200
    assert bedrock.invoke_model.call_count == 2
    sleep.assert_called_once_with(2)


def test_about_filter_answers_429_when_bedrock_stays_throttled(mod, captured, monkeypatch):
    bedrock = mod._factory.clients["bedrock-runtime"]
    bedrock.invoke_model.side_effect = bedrock.exceptions.ThrottlingException("slow down")
    sleep = mock.Mock()
    monkeypatch.setattr(mod.time, "sleep", sleep)

    response = mod.handler(event(page=0, about="anything"), None)

    # API Gateway times out at 29 s, so the waits stay well under it and the browser is told to retry.
    assert bedrock.invoke_model.call_count == 3
    assert [c.args[0] for c in sleep.call_args_list] == [2, 4]
    assert response["statusCode"] == 429
    assert response["headers"]["Access-Control-Allow-Origin"] == "*"
    assert "try again" in json.loads(response["body"])["message"]
    assert captured["query"] is None


def _server_error():
    from botocore.exceptions import ClientError
    return ClientError({"Error": {"Code": "InternalServerException"},
                        "ResponseMetadata": {"HTTPStatusCode": 500}}, "InvokeModel")


def _read_timeout():
    from botocore.exceptions import ReadTimeoutError
    return ReadTimeoutError(endpoint_url="https://bedrock-runtime")


@pytest.mark.parametrize("code, http, status", [
    ("ModelNotReadyException", 429, 429),   # the model is scaling up: busy, try again
    ("ModelTimeoutException", 408, 503),
])
def test_about_filter_retries_a_model_that_is_not_ready_or_slow(mod, captured, monkeypatch, code, http, status):
    from botocore.exceptions import ClientError
    bedrock = mod._factory.clients["bedrock-runtime"]
    error = ClientError({"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": http}}, "InvokeModel")
    monkeypatch.setattr(mod.time, "sleep", mock.Mock())

    bedrock.invoke_model.side_effect = [error, embedding_response([0.0, 1.0, 0.0, 0.0])]
    assert mod.handler(event(page=0, about="anything"), None)["statusCode"] == 200

    bedrock.invoke_model.side_effect = error
    assert mod.handler(event(page=0, about="anything"), None)["statusCode"] == status


def test_about_filter_retries_a_timeout_or_server_error(mod, captured, monkeypatch):
    """The client makes one attempt, so the handler retries brief failures as well as throttling."""
    bedrock = mod._factory.clients["bedrock-runtime"]
    bedrock.invoke_model.side_effect = [_read_timeout(), _server_error(), embedding_response([0.0, 0.0, 1.0, 0.0])]
    sleep = mock.Mock()
    monkeypatch.setattr(mod.time, "sleep", sleep)

    response = mod.handler(event(page=0, about="anything"), None)

    assert response["statusCode"] == 200
    assert bedrock.invoke_model.call_count == 3
    assert [c.args[0] for c in sleep.call_args_list] == [2, 4]


def test_about_filter_answers_503_with_cors_when_bedrock_keeps_failing(mod, captured, monkeypatch):
    bedrock = mod._factory.clients["bedrock-runtime"]
    throttle = bedrock.exceptions.ThrottlingException("slow down")
    bedrock.invoke_model.side_effect = [_read_timeout(), _server_error(), _read_timeout()]
    monkeypatch.setattr(mod.time, "sleep", mock.Mock())

    response = mod.handler(event(page=0, about="anything"), None)

    # No attempt was throttled, so the answer is 503, still readable by the browser.
    assert response["statusCode"] == 503
    assert response["headers"]["Access-Control-Allow-Origin"] == "*"
    assert "try again" in json.loads(response["body"])["message"]
    assert captured["query"] is None


def test_a_throttled_search_stays_busy_when_a_later_attempt_times_out(mod, captured, monkeypatch):
    bedrock = mod._factory.clients["bedrock-runtime"]
    throttle = bedrock.exceptions.ThrottlingException("slow down")
    bedrock.invoke_model.side_effect = [throttle, _read_timeout(), _server_error()]
    monkeypatch.setattr(mod.time, "sleep", mock.Mock())

    response = mod.handler(event(page=0, about="anything"), None)

    assert response["statusCode"] == 429
    assert "busy" in json.loads(response["body"])["message"]


def test_retries_stop_when_another_wait_and_attempt_would_pass_the_budget(mod, captured, monkeypatch):
    """Slow attempts use up the time, so the handler answers before API Gateway's 29 s instead of retrying."""
    bedrock = mod._factory.clients["bedrock-runtime"]
    bedrock.invoke_model.side_effect = _read_timeout()
    clock = iter([0.0, 7.0, 16.0])  # deadline set at 0; after attempt 1 at 7 s; after attempt 2 at 16 s
    monkeypatch.setattr(mod.time, "monotonic", lambda: next(clock))
    sleep = mock.Mock()
    monkeypatch.setattr(mod.time, "sleep", sleep)

    response = mod.handler(event(page=0, about="anything"), None)

    # 7 + 2 + 7 fits in 18 s, so one retry runs; 16 + 4 + 7 does not, so there is no third attempt.
    assert bedrock.invoke_model.call_count == 2
    assert [c.args[0] for c in sleep.call_args_list] == [2]
    assert response["statusCode"] == 503


def test_retry_budget_matches_the_client_timeouts(mod):
    config = mod._factory.client_kwargs["bedrock-runtime"]["config"]
    assert mod.attempt_seconds == config.connect_timeout + config.read_timeout
    assert mod.embedding_budget_seconds + 10 <= 29


@pytest.mark.parametrize("code, status, status_code", [
    ("AccessDeniedException", 403, 502),
    ("ResourceNotFoundException", 404, 502),
    ("ValidationException", 400, 400),
])
def test_about_filter_answers_a_client_error_once_with_cors(mod, captured, code, status, status_code):
    """A bare raise would reach the browser as a 502 without CORS headers, which it cannot read."""
    from botocore.exceptions import ClientError
    bedrock = mod._factory.clients["bedrock-runtime"]
    bedrock.invoke_model.side_effect = ClientError(
        {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, "InvokeModel")

    response = mod.handler(event(page=0, about="anything"), None)

    assert bedrock.invoke_model.call_count == 1
    assert response["statusCode"] == status_code
    assert response["headers"]["Access-Control-Allow-Origin"] == "*"
    assert json.loads(response["body"])["message"]
    assert captured["query"] is None


@pytest.mark.parametrize("evt", [
    {},
    {"queryStringParameters": None},
    {"queryStringParameters": {"about": "cats"}},
    {"queryStringParameters": {"page": "-1"}},
    {"queryStringParameters": {"page": "one"}},
    {"queryStringParameters": {"page": "\u00b2"}},  # str.isdigit() accepts "²", int() does not
    {"queryStringParameters": {"page": "1 "}},
])
def test_missing_or_bad_page_answers_400(mod, captured, evt):
    response = mod.handler(evt, None)
    assert response["statusCode"] == 400
    assert response["headers"]["Access-Control-Allow-Origin"] == "*"
    assert captured["query"] is None


@pytest.mark.parametrize("value", [
    "2024-02-07",
    "2024-02-07T16:00:00.000Z",
    "2024-02-07T16:00:00.000Z|",
    "2024-13-07T16:00:00.000Z|2024-02-15T16:00:00.000Z",
    "a|b|c",
])
def test_a_malformed_upload_range_answers_400_with_cors(mod, captured, value):
    response = mod.handler(event(page=0, uploadedBetween=value), None)
    assert response["statusCode"] == 400
    assert response["headers"]["Access-Control-Allow-Origin"] == "*"
    assert captured["query"] is None


def test_the_query_error_is_kept_when_the_rollback_fails_too(mod, monkeypatch):
    def broken_all(self):
        raise RuntimeError("connection dropped")

    monkeypatch.setattr(Query, "all", broken_all)
    monkeypatch.setattr(mod.session, "rollback", mock.Mock(side_effect=RuntimeError("connection closed")))
    with pytest.raises(RuntimeError, match="connection dropped"):
        mod.handler(event(page=0), None)


def test_about_filter_raises_other_bedrock_errors(mod, captured):
    bedrock = mod._factory.clients["bedrock-runtime"]
    bedrock.invoke_model.side_effect = ValueError("access denied")

    with pytest.raises(ValueError, match="access denied"):
        mod.handler(event(page=0, about="anything"), None)


def test_all_filters_combined(mod, captured):
    bedrock = mod._factory.clients["bedrock-runtime"]
    bedrock.invoke_model.return_value = embedding_response([1.0, 0.0, 0.0, 0.0])

    mod.handler(
        event(
            page=0,
            videoNameContains="clip",
            uploadedBetween="2024-01-01T00:00:00.000Z|2024-12-31T00:00:00.000Z",
            about="cats",
        ),
        None,
    )
    sql, params = compiled(captured["query"])
    assert "LIKE" in sql and "BETWEEN" in sql and "<=>" in sql
    assert set(params) == {"name", "start", "stop"}
