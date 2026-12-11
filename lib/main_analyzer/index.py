# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Entry point of the main analyzer ECS task. The logic lives in the sibling modules imported below."""
import os, json
import logging

from settings import (  # noqa: F401  (re-exported for callers that import from index)
    ssm, session, engine, Base, model_id, vqa_model_id, embedding_model_id,
    bucket_name, frame_interval, video_s3_path, transcription_folder, transcription_job_name,
    label_detection_job_id, label_detection_enabled, transcription_enabled,
    summary_folder, entity_sentiment_folder, video_script_folder, video_caption_folder,
)
from findings import CelebrityFinding, FaceFinding, ObjectFinding  # noqa: F401
from preprocessor import VideoPreprocessor, VideoPreprocessorBedrockVQA  # noqa: F401
from analyzer import VideoAnalyzer, VideoAnalyzerBedrock  # noqa: F401


def handler():
    video_name = os.path.basename(video_s3_path)
    video_path= '/'.join(video_s3_path.split('/')[1:])
    video_transcript_s3_path = f"{transcription_folder}/{video_path}.txt"

    try:
        # Initiate class for video preprocessing
        video_preprocessor = VideoPreprocessorBedrockVQA( 
            label_detection_job_id=label_detection_job_id,
            transcription_job_name=transcription_job_name,
            bucket_name=bucket_name,
            video_s3_path=video_s3_path,
            video_transcript_s3_path=video_transcript_s3_path,
            frame_interval=frame_interval,
            vqa_model_name=vqa_model_id
        )
        # Wait for extraction jobs to finish
        video_preprocessor.wait_for_dependencies()
        
        # Preprocess and extract information
        visual_objects, visual_scenes, visual_captions, visual_texts, transcript, celebrities, faces = video_preprocessor.run()
        
        # Initiate class for video analysis
        video_analyzer = VideoAnalyzerBedrock(
            model_name=model_id, 
            embedding_model_name=embedding_model_id,
            bucket_name=bucket_name,
            video_name=video_name,
            video_path=video_path,
            visual_objects=visual_objects,
            visual_scenes=visual_scenes,
            visual_captions=visual_captions,
            visual_texts=visual_texts, 
            transcript=transcript,
            celebrities=celebrities,
            faces=faces,
            summary_folder=summary_folder,
            entity_sentiment_folder=entity_sentiment_folder,
            video_script_folder=video_script_folder,
            transcription_job_name=transcription_job_name
        )
        # Run video analysis
        video_analyzer.run()

        # Store results to S3 and database
        video_analyzer.store()

    except Exception as err:
        logging.error(f"Unexpected {err=}, {type(err)=}")
        raise

    return {
        'statusCode': 200,
        'body': json.dumps({"main_analyzer": "success"})
    }


if __name__ == "__main__":
    handler()
