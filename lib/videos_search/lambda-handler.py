# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

import os, json, re, time
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, ConnectionError as BotoConnectionError, ReadTimeoutError
from sqlalchemy import create_engine, event, Column, DateTime, String, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, mapped_column
from sqlalchemy.sql import bindparam
from pgvector.sqlalchemy import Vector
from datetime import datetime

# The handler retries throttling itself, within API Gateway's 29 seconds, so the client makes a single attempt
# (total_max_attempts counts the first call; max_attempts would still allow a retry).
bedrock = boto3.client("bedrock-runtime", config=Config(retries={"total_max_attempts": 1}, connect_timeout=2, read_timeout=5))
secrets_manager = boto3.client('secretsmanager')

reader_endpoint = os.environ['DB_READER_ENDPOINT']
database_name = os.environ['DATABASE_NAME']
video_table_name = os.environ['VIDEO_TABLE_NAME']
secret_name = os.environ['SECRET_NAME']
embedding_model_id = os.environ["EMBEDDING_MODEL_ID"]
embedding_dimension = int(os.environ['EMBEDDING_DIMENSION'])
acceptable_embedding_distance = float(os.environ['ACCEPTABLE_EMBEDDING_DISTANCE'])
display_page_size = int(os.environ['DISPLAY_PAGE_SIZE'])
embedding_attempts = 3  # waits 2 s, then 4 s, between attempts
attempt_seconds = 2 + 5  # the client's connect and read timeouts
embedding_budget_seconds = 18  # leaves about 10 s of API Gateway's 29 s for the secret and the query


engine = create_engine(f'postgresql+psycopg2://{reader_endpoint}:5432/{database_name}')


@event.listens_for(engine, "do_connect")
def use_current_credentials(dialect, connection_record, cargs, cparams):
    # Read the secret for each new connection, so a warm environment picks up a rotated password.
    credentials = json.loads(secrets_manager.get_secret_value(SecretId=secret_name)["SecretString"])
    cparams["user"] = credentials["username"]
    cparams["password"] = credentials["password"]


Base = declarative_base()

Session = sessionmaker(bind=engine)  
session = Session()

class Videos(Base):
    __tablename__ = video_table_name
    
    name = Column(String(200), primary_key=True, nullable=False)
    uploaded_at = Column(DateTime(timezone=True), nullable=False)
    summary = Column(Text)
    summary_embedding = mapped_column(Vector(int(embedding_dimension)))


def json_response(status_code, payload):
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*"
        },
        "body": json.dumps(payload)
    }


# Bedrock answers these with a 4xx status, but they pass: the model is scaling up or took too long.
BUSY_ERROR_CODES = {"ModelNotReadyException"}
TRANSIENT_ERROR_CODES = BUSY_ERROR_CODES | {"ModelTimeoutException"}


def error_code(error):
    return error.response.get("Error", {}).get("Code") if isinstance(error, ClientError) else None


def is_retryable(error):
    """Throttling, a timeout, a dropped connection or a Bedrock server error is worth another attempt."""
    if isinstance(error, (ReadTimeoutError, BotoConnectionError)):
        return True
    if isinstance(error, ClientError):
        return (error_code(error) in TRANSIENT_ERROR_CODES
                or error.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0) >= 500)
    return False


# The milliseconds are kept: the UI ends a day at 23:59:59.999, and dropping them would miss that last second.
UPLOADED_BETWEEN = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3})Z\|(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3})Z")


def parse_uploaded_between(value):
    """The start and stop of "2024-02-07T16:00:00.000Z|2024-02-15T16:00:00.000Z", or None if it is not like that."""
    match = UPLOADED_BETWEEN.fullmatch(value)
    if not match:
        return None
    try:
        return [datetime.strptime(part, "%Y-%m-%dT%H:%M:%S.%f") for part in match.groups()]
    except ValueError:  # e.g. month 13
        return None


def handler(event, context):
    params = event.get("queryStringParameters") or {}

    # API Gateway requires page, but the function can also be invoked directly.
    if not re.fullmatch(r"[0-9]+", str(params.get("page", ""))):
        return json_response(400, {"message": "page must be a whole number, 0 or more."})
    page = int(params["page"])
    uploaded_between = params.get("uploadedBetween")
    upload_range = None
    if uploaded_between is not None:
        upload_range = parse_uploaded_between(uploaded_between)
        if upload_range is None:
            return json_response(400, {"message": "uploadedBetween must be two ISO times such as 2024-02-07T16:00:00.000Z|2024-02-15T16:00:00.000Z."})
    # API Gateway has already URL-decoded these, so they are used as they are (decoding again would turn
    # a search for "100%25" into "100%").
    video_name_contains = params.get("videoNameContains")
    about = params.get("about")
   
    # Use SQLAlchemy to search videos with the 3 filters above.
    videos = session.query(Videos.name)
    if video_name_contains is not None:
        video_name_contains_param = bindparam("name")
        videos = videos.filter(Videos.name.like(video_name_contains_param, escape="\\"))
    if upload_range is not None:
        start, stop = upload_range
        start_param = bindparam("start")
        stop_param = bindparam("stop")
        videos = videos.filter(Videos.uploaded_at.between(start_param, stop_param))
    if about is not None:
        # Get the embedding for the video topic
        body = json.dumps({
            "texts":[about],
            "input_type": "search_query",
        })
        response = None
        throttled = False
        deadline = time.monotonic() + embedding_budget_seconds
        for attempt in range(embedding_attempts):
            try:
                response = bedrock.invoke_model(body=body, modelId=embedding_model_id)
                break
            except bedrock.exceptions.ThrottlingException:
                print("Amazon Bedrock throttling exception")
                throttled = True
            except Exception as error:
                if isinstance(error, ClientError) and not is_retryable(error):
                    # Answer with CORS headers, so the browser can show it, instead of a bare 502.
                    print(f"Amazon Bedrock call failed: {error!r}")
                    if error.response.get("Error", {}).get("Code") == "ValidationException":
                        return json_response(400, {"message": "That search text can't be used. Try a shorter or different one."})
                    return json_response(502, {"message": "Search failed. Please try again later."})
                if not is_retryable(error):
                    raise
                print(f"Amazon Bedrock call failed, will retry: {error!r}")
                # Once any attempt was throttled, a later timeout still means "busy", not "unavailable".
                throttled = throttled or error_code(error) in BUSY_ERROR_CODES
            if attempt + 1 < embedding_attempts:
                # API Gateway gives up after 29 seconds, and the database query still has to run, so
                # retry only while another wait and attempt fit in the embedding budget.
                wait = 2 ** (attempt + 1)
                if time.monotonic() + wait + attempt_seconds > deadline:
                    break
                time.sleep(wait)
        if response is None:
            # Tell the browser to try again (with CORS headers, so it can read the answer) instead of
            # holding the request open past API Gateway's limit.
            if throttled:
                return json_response(429, {"message": "Search is busy. Please try again in a moment."})
            return json_response(503, {"message": "Search is unavailable. Please try again in a moment."})

        # Disabling semgrep rule for checking data size to be loaded to JSON as the source is from Amazon Bedrock
        # nosemgrep: python.aws-lambda.deserialization.tainted-json-aws-lambda.tainted-json-aws-lambda
        about_embedding = json.loads(response.get("body").read().decode())['embeddings'][0]

        videos = videos.filter(Videos.summary_embedding.cosine_distance(about_embedding) < acceptable_embedding_distance)
        videos = videos.order_by(Videos.summary_embedding.cosine_distance(about_embedding))
    
    videos = videos.order_by(Videos.uploaded_at.desc())

    if video_name_contains is not None:
       # A % or _ the user types is a literal character, not a LIKE wildcard.
       escaped_name = video_name_contains.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
       videos = videos.params(name=f"%{escaped_name}%")
    if uploaded_between is not None:
       videos = videos.params(start=start, stop=stop)

    videos = videos.offset(page*display_page_size).limit(display_page_size+1)
    
    try:
        video_names = [v.name for v in videos.all()]
    finally:
        # The session lives as long as the warm environment, so end the transaction even when the query
        # fails (a failover, a dropped connection), or every later search would fail on it.
        try:
            session.rollback()
        except Exception as error:
            # On a dead connection the rollback fails too; keep the query's own error as the one raised.
            print(f"Rollback after the search query failed: {error!r}")

    next_page = None
    if len(video_names) > display_page_size:
        video_names = video_names[:display_page_size]
        next_page = page + 1

    response_payload = {
        "videos": video_names,
        "pageSize": display_page_size,
    }
    if next_page is not None: response_payload['nextPage'] = next_page

    response = {
        "statusCode": 200,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*"
        },
        "body": json.dumps(response_payload)
    }

    return response