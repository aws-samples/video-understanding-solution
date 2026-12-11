# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

import json, os, time
import boto3
import psycopg2
from psycopg2 import sql

database_name = os.environ['DATABASE_NAME']
video_table_name = os.environ['VIDEO_TABLE_NAME']
entities_table_name = os.environ['ENTITIES_TABLE_NAME']
content_table_name = os.environ['CONTENT_TABLE_NAME']
secret_name = os.environ['SECRET_NAME']
embedding_dimension = os.environ["EMBEDDING_DIMENSION"]
writer_endpoint = os.environ['DB_WRITER_ENDPOINT']

def ddl(*parts):
    """Join fixed SQL text and quoted identifiers or literals into one statement."""
    return sql.Composed([part if isinstance(part, sql.Composable) else sql.SQL(part) for part in parts])


class Database():
    def __init__(self, writer, database_name, embedding_dimension, port=5432):
        self.writer_endpoint = writer
        self.username = None
        self.password = None
        self.port = port
        self.database_name = database_name
        self.video_table_name = video_table_name
        self.entities_table_name = entities_table_name 
        self.content_table_name = content_table_name 
        self.secret_name = secret_name
        self.embedding_dimension = embedding_dimension
        self.conn = None
    
    def fetch_credentials(self):
        secrets_manager = boto3.client('secretsmanager')
        credentials = json.loads(secrets_manager.get_secret_value(SecretId=self.secret_name)["SecretString"])
        self.username = credentials["username"]
        self.password = credentials["password"]
    
    def connect_for_writing(self, attempts=6, first_wait_seconds=5):
        if self.username is None or self.password is None: self.fetch_credentials()

        # On the first deployment the writer instance can still be starting. A failure here fails the
        # deployment, and the rollback cannot delete the protected cluster, so wait for it a while
        # (5 + 10 + 20 + 40 + 80 s at most, well inside the function's 15 minutes).
        attempt = 0
        while True:
            try:
                self.conn = psycopg2.connect(host=self.writer_endpoint, port=self.port, user=self.username,
                                             password=self.password, database=self.database_name, connect_timeout=10)
                return self.conn
            except psycopg2.OperationalError as error:
                attempt += 1
                if attempt == attempts:
                    raise
                wait = first_wait_seconds * 2 ** (attempt - 1)
                print(f"Database not reachable yet, retrying in {wait} s: {error}")
                time.sleep(wait)
    
    def close_connection(self):
        if self.conn is not None:
            self.conn.close()
        self.conn = None
    
    def setup_vector_db(self, embedding_dimension):
        if self.conn is None:
            self.connect_for_writing()
        
        cur = self.conn.cursor()

        # Create pgVector extension
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        # Table names come from the stack's settings. They are quoted as identifiers and the
        # embedding dimension is passed as an integer, so no setting can change the statements.
        videos = sql.Identifier(self.video_table_name)
        entities = sql.Identifier(self.entities_table_name)
        content = sql.Identifier(self.content_table_name)
        dimension = sql.Literal(int(embedding_dimension))
        statements = [
            # Videos table and its indexes
            ddl("CREATE TABLE IF NOT EXISTS ", videos, " (name varchar(200) PRIMARY KEY NOT NULL, uploaded_at timestamp without time zone NOT NULL DEFAULT (current_timestamp AT TIME ZONE 'UTC'), summary text, summary_embedding vector(", dimension, "));"),
            ddl("CREATE INDEX IF NOT EXISTS name_index ON ", videos, " (name);"),
            ddl("CREATE INDEX IF NOT EXISTS uploaded_at_index ON ", videos, " (uploaded_at);"),
            ddl("CREATE INDEX IF NOT EXISTS name_and_uploaded_at_index ON ", videos, " (name, uploaded_at);"),
            # Entities table
            ddl("CREATE TABLE IF NOT EXISTS ", entities, " (id bigserial PRIMARY KEY NOT NULL, name VARCHAR(100) NOT NULL, sentiment VARCHAR(20), reason text, video_name varchar(200) NOT NULL REFERENCES ", videos, "(name));"),
            # Content table
            ddl("CREATE TABLE IF NOT EXISTS ", content, " (id bigserial PRIMARY KEY NOT NULL, chunk text NOT NULL, chunk_embedding vector(", dimension, "), video_name varchar(200) NOT NULL REFERENCES ", videos, "(name));"),
        ]
        for statement in statements:
            cur.execute(statement)

        self.conn.commit()
        cur.close()
        return True
    
def on_event(event, context):
    request_type = event['RequestType'].lower()
    if request_type == 'create':
        return on_create(event)
    if request_type == 'update':
        return on_update(event)
    if request_type == 'delete':
        return on_delete(event)
    raise Exception(f'Invalid request type: {request_type}')


def on_create(event):
    db = Database(writer=writer_endpoint, database_name = database_name, embedding_dimension = embedding_dimension)
    try:
        db.setup_vector_db(embedding_dimension)
    except Exception as e:
        # Fail the custom resource so CloudFormation reports the problem instead of
        # finishing a stack whose database has no tables.
        print(f"Database setup failed: {e}")
        raise
    finally:
        db.close_connection()
    
    return {'PhysicalResourceId': "VectorDBDatabaseSetup"}


def on_update(event):
    physical_id = event["PhysicalResourceId"]
    print("no op")
    #return {'PhysicalResourceId': physical_id}
    return {'PhysicalResourceId': "VectorDBDatabaseSetup"}

def on_delete(event):
    physical_id = event["PhysicalResourceId"]
    print("no op")
    #return {'PhysicalResourceId': physical_id}
    return {'PhysicalResourceId': "VectorDBDatabaseSetup"}
