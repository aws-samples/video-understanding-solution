# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Model IDs, folder names and other settings shared by the stack modules."""
import os

model_id = "us.anthropic.claude-sonnet-5-5"
vqa_model_id = "us.anthropic.claude-haiku-5-5"
frame_interval = "1000" # milliseconds
fast_model_id = "us.anthropic.claude-haiku-5-5"
balanced_model_id = "us.anthropic.claude-sonnet-5-5"
embedding_model_id = "cohere.embed-multilingual-v3"
# Regions the "us." Claude inference profiles above may route requests to: every US commercial region, since a "us." inference profile routes only within the US and AWS can add
# regions to a profile. Listing them keeps the model ARNs free of a region wildcard.
inference_profile_regions = ["us-east-1", "us-east-2", "us-west-1", "us-west-2"]
raw_folder = "source"
summary_folder = "summary"
video_script_folder = "video_timeline"
video_caption_folder = "captions"
transcription_root_folder = "audio_transcript"
transcription_folder = f"{transcription_root_folder}/{raw_folder}"
entity_sentiment_folder = "entities"
database_name = "videos"
video_table_name = "videos"
entities_table_name = "entities"
content_table_name = "content"
embedding_dimension = 1024
video_search_by_summary_acceptable_embedding_distance = 0.50 # Using cosine distance
videos_api_resource = "videos"
visual_objects_detection_confidence_threshold = 30.0
visual_extraction_prompt_name = "vus-visual-extraction-prompt"
visual_extraction_prompt_variant_name = "claude3"
visual_extraction_prompt_version_description = "Default version"

BASE_DIR = os.getcwd()
CONFIG_LABEL_DETECTION_ENABLED = "label_detection_enabled" # Value is "1" or "0"
CONFIG_TRANSCRIPTION_ENABLED = "transcription_enabled" # Value is "1" or "0"
CONFIG_VISUAL_EXTRACTION_PROMPT = "visual_extraction_prompt" # Value is a JSON

with open('./lib//main_analyzer/default_visual_extraction_system_prompt.txt', 'r') as file:
    default_visual_extraction_system_prompt = file.read()
with open('./lib/main_analyzer/default_visual_extraction_task_prompt.txt', 'r') as file:
    default_visual_extraction_task_prompt = file.read()
