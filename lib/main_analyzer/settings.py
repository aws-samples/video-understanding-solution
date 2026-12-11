# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Configuration from the ECS task environment, AWS clients and the database session shared by the analyzer modules."""
import os, json
import logging

import boto3
from sqlalchemy import create_engine, event
from sqlalchemy.engine import URL
from sqlalchemy.orm import sessionmaker, declarative_base

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(threadName)s - %(message)s')

CONFIG_LABEL_DETECTION_ENABLED = "label_detection_enabled"
CONFIG_TRANSCRIPTION_ENABLED = "transcription_enabled"

secrets_manager = boto3.client('secretsmanager')
ssm = boto3.client('ssm')

model_id = os.environ["MODEL_ID"]
vqa_model_id = os.environ["VQA_MODEL_ID"]
frame_interval = os.environ['FRAME_INTERVAL']
embedding_model_id = os.environ["EMBEDDING_MODEL_ID"]
embedding_dimension = os.environ['EMBEDDING_DIMENSION']
bucket_name = os.environ["BUCKET_NAME"]
raw_folder = os.environ["RAW_FOLDER"]
video_script_folder = os.environ["VIDEO_SCRIPT_FOLDER"]
transcription_folder = os.environ["TRANSCRIPTION_FOLDER"]
entity_sentiment_folder = os.environ["ENTITY_SENTIMENT_FOLDER"]
summary_folder = os.environ["SUMMARY_FOLDER"]
video_caption_folder = os.environ["VIDEO_CAPTION_FOLDER"]

database_name = os.environ['DATABASE_NAME']
video_table_name = os.environ['VIDEO_TABLE_NAME']
entities_table_name = os.environ['ENTITIES_TABLE_NAME']
content_table_name = os.environ['CONTENT_TABLE_NAME']
secret_name = os.environ['SECRET_NAME']
writer_endpoint = os.environ['DB_WRITER_ENDPOINT']

video_s3_path = os.environ['VIDEO_S3_PATH'] 
transcription_job_name = os.environ['TRANSCRIPTION_JOB_NAME']
label_detection_job_id = os.environ['LABEL_DETECTION_JOB_ID']
label_detection_enabled = True if os.environ[CONFIG_LABEL_DETECTION_ENABLED] == "1" else False
transcription_enabled = True if os.environ[CONFIG_TRANSCRIPTION_ENABLED] == "1" else False

ssm_parameter_name = os.environ['CONFIG_PARAMETER_NAME']

# The login is not part of the URL: it is read from the secret for each new connection (below).
engine = create_engine(URL.create("postgresql+psycopg2", host=writer_endpoint, port=5432, database=database_name))


@event.listens_for(engine, "do_connect")
def use_current_credentials(dialect, connection_record, cargs, cparams):
    # The analyzer first connects when it stores the results, at the end of a long analysis, so the
    # password is read then rather than at start-up, in case the 30-day rotation ran in between.
    credentials = json.loads(secrets_manager.get_secret_value(SecretId=secret_name)["SecretString"])
    cparams["user"] = credentials["username"]
    cparams["password"] = credentials["password"]
Base = declarative_base()

Session = sessionmaker(bind=engine)  
session = Session()
