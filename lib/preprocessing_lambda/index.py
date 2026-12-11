# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

import json, os
import boto3
from datetime import datetime, timezone
from sqlalchemy import create_engine, event, Column, Text, DateTime, String, func
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import mapped_column, sessionmaker
from sqlalchemy.sql import bindparam
from sqlalchemy.dialects.postgresql import insert as db_insert
from pgvector.sqlalchemy import Vector

database_name = os.environ['DATABASE_NAME']
video_table_name = os.environ['VIDEO_TABLE_NAME']
secret_name = os.environ['SECRET_NAME']
configuration_parameter_name = os.environ['CONFIGURATION_PARAMETER_NAME']
writer_endpoint = os.environ['DB_WRITER_ENDPOINT']
embedding_dimension = os.environ['EMBEDDING_DIMENSION']
CONFIG_LABEL_DETECTION_ENABLED = "label_detection_enabled"
CONFIG_TRANSCRIPTION_ENABLED = "transcription_enabled"

ssm = boto3.client('ssm')
secrets_manager = boto3.client('secretsmanager')


engine = create_engine(f'postgresql+psycopg2://{writer_endpoint}:5432/{database_name}')


@event.listens_for(engine, "do_connect")
def use_current_credentials(dialect, connection_record, cargs, cparams):
    # Read the secret for each new connection, so a warm environment picks up a rotated password.
    credentials = json.loads(secrets_manager.get_secret_value(SecretId=secret_name)["SecretString"])
    cparams["user"] = credentials["username"]
    cparams["password"] = credentials["password"]


Base = declarative_base()

class Videos(Base):
    __tablename__ = video_table_name
    
    name = Column(String(200), primary_key=True, nullable=False)
    uploaded_at = Column(DateTime(timezone=True), nullable=False)
    summary = Column(Text)
    summary_embedding = mapped_column(Vector(int(embedding_dimension)))
    
Session = sessionmaker(bind=engine)  
session = Session()
    
def handler(event, context):
    video_s3_path = event["videoS3Path"]

    # Get the name of the video along with its folder location from the raw_folder.
    video_name = '/'.join(video_s3_path.split('/')[1:]) #os.path.basename(video_s3_path)

    # Validate video file extension. Only .mp4, .MP4, .mov, and .MOV are allowed.
    if video_name[-4:] not in [".mp4", ".MP4", ".mov", ".MOV"]:
        return {
            'statusCode': 400,
            'body': json.dumps({"preprocessing": "Unsupported video file extension. Only .mp4, .MP4, .mov, and .MOV are allowed."})
        }

    # Parameterize
    video_name_param = bindparam('name') 
    uploaded_at_param = bindparam('uploaded_at')

    upsert = db_insert(Videos).values(
        name=video_name_param,
        uploaded_at=uploaded_at_param
    )

    upsert = upsert.on_conflict_do_update(
        constraint=f"{video_table_name}_pkey",
        set_={
            Videos.uploaded_at: uploaded_at_param
        }
    )


    configuration_parameter_json = ssm.get_parameter(
        Name=configuration_parameter_name
    )['Parameter']['Value']
    configuration_parameter = json.loads(configuration_parameter_json)


    # session.begin() commits when the block ends and rolls back if it raises, so the warm environment's
    # session never stays in a failed transaction.
    with session.begin():
        date_now = datetime.now(timezone.utc)
        session.execute(upsert, {
            "name": video_name,
            "uploaded_at": date_now
        })

    return {
        'statusCode': 200,
        'body': {
            "preprocessing": "success",
            CONFIG_LABEL_DETECTION_ENABLED:configuration_parameter[CONFIG_LABEL_DETECTION_ENABLED],
            CONFIG_TRANSCRIPTION_ENABLED:configuration_parameter[CONFIG_TRANSCRIPTION_ENABLED]
        }
    }
