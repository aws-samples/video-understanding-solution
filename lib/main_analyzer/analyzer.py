"""Video analysis: video timeline, summary, entities and embeddings with Amazon Bedrock, stored in S3 and Aurora."""
import time, json, copy, math, re
from abc import ABC, abstractmethod
from typing import Union
import logging

import boto3
from botocore.config import Config
from sqlalchemy import Column, DateTime, String, Text, Integer, ForeignKey, update
from sqlalchemy.orm import mapped_column
from pgvector.sqlalchemy import Vector

from findings import CelebrityFinding, FaceFinding, ObjectFinding
from settings import (
    Base, session, bucket_name, embedding_dimension, video_table_name, entities_table_name, content_table_name,
    summary_folder, entity_sentiment_folder, video_script_folder, video_caption_folder,
    transcription_job_name, transcription_enabled,
)


class VideoAnalyzer(ABC):
    def __init__(self, 
        bucket_name: str,
        video_name: str, 
        video_path: str, 
        visual_objects: dict[int, list[str]],
        visual_scenes: dict[int, str], 
        visual_captions: dict[int, str],
        visual_texts: dict[int, list[str]], 
        transcript: dict,
        celebrities: dict[int, list[str]],
        faces: dict[int, list[str]],
        summary_folder: str,
        entity_sentiment_folder: str,
        video_script_folder: str,
        transcription_job_name: str,
        ):

        self.s3_client = boto3.client("s3")
        self.transcribe_client = boto3.client("transcribe")
        self.bucket_name: str = bucket_name
        self.summary_folder: str = summary_folder
        self.entity_sentiment_folder: str = entity_sentiment_folder
        self.transcription_job_name: str = transcription_job_name
        self.video_script_folder: str = video_script_folder
        self.video_caption_folder: str = video_caption_folder
        self.video_name: str = video_name
        self.video_path: str = video_path
        self.original_visual_objects: dict[int, list[ObjectFinding]] = visual_objects
        self.original_visual_scenes: dict[int, str] = visual_scenes
        self.original_visual_captions: dict[int, str] = visual_captions
        self.original_visual_texts: dict[int, list[str]] = visual_texts
        self.original_transcript: dict = transcript
        self.original_celebrities: dict[int, list[CelebrityFinding]] = celebrities
        self.original_faces: dict[int, list[FaceFinding]] = faces
        self.visual_objects: list[list[Union[int, list[str]]]] = []
        self.visual_scenes: list[list[Union[int, str]]] = []
        self.visual_captions: list[list[Union[int, str]]] = []
        self.visual_texts: list[list[Union[int, list[str]]]] = []
        self.transcript: list[list[Union[int, str]]] = []
        self.celebrities:list[list[Union[int, list[str]]]]  = []
        self.faces: list[list[Union[int, list[str]]]]  = []
        self.video_script_chunk_size_for_summary_generation: int = 100000 # characters
        self.video_script_chunk_overlap_for_summary_generation: int = 500 # characters
        self.video_script_chunk_size_for_entities_extraction: int = 50000 #10000 # characters
        self.video_script_chunk_overlap_for_entities_extraction: int = 500 #200 # characters
        self.embedding_storage_chunk_size: int = 2048 #10000 # Number of characters, which depends on the embedding model
        self.text_similarity_score: float = 0.9
        self.objects_similarity_score: float = 0.8
        self.video_rolling_summary: str = ""
        self.video_rolling_sentiment: str = ""
        self.combined_video_script: str = ""
        self.all_combined_video_script: str = ""
        self.combined_visual_captions: str = ""
        self.llm_parameters: dict = {}
        self.summary: str = ""
        self.entities: str = ""
        self.video_script: str = ""
        self.language_code: str = ""
    
    class Videos(Base):
        __tablename__ = video_table_name
        
        name = Column(String(200), primary_key=True, nullable=False)
        uploaded_at = Column(DateTime(timezone=True), nullable=False)
        summary = Column(Text)
        summary_embedding = mapped_column(Vector(int(embedding_dimension)))

    class Entities(Base):
        __tablename__ = entities_table_name
        
        id = Column(Integer, primary_key=True) 
        name = Column(String(100), nullable=False)
        sentiment = Column(String(20))
        reason = Column(Text)
        video_name = Column(ForeignKey(f"{video_table_name}.name"), nullable=False)
        
    class Contents(Base):
        __tablename__ = content_table_name
        
        id = Column(Integer, primary_key=True)
        chunk = Column(Text, nullable=False)
        chunk_embedding = Column(Vector(int(embedding_dimension))) 
        video_name = Column(ForeignKey(f"{video_table_name}.name"), nullable=False)
  
    @abstractmethod
    def call_llm(self, system_prompt, prompt, prefilled_response):
        pass
    
    @abstractmethod
    def call_embedding_llm(self, document):
        pass
    
    def preprocess_visual_objects(self):
        visual_objects_across_timestamps = dict(sorted(copy.deepcopy(self.original_visual_objects).items()))

        timestamp_millis: int
        visual_objects_at_particular_timestamp: list
        for timestamp_millis, visual_objects_at_particular_timestamp in list(visual_objects_across_timestamps.items()):
            visual_objects_at_particular_timestamp.sort(key=lambda object_finding: object_finding.confidence_score, reverse=True)
            
            # Find the top N of the identified visual objects who have confidence score >= threshold, and return the object label name only
            top_n_threshold = ObjectFinding.top_n_threshold
            visual_objects_at_particular_timestamp = [object_finding.display() for object_finding in filter(lambda obj: obj.confidence_score >= ObjectFinding.confidence_score_threshold, visual_objects_at_particular_timestamp )][:top_n_threshold]
      
        self.visual_objects = sorted(visual_objects_across_timestamps.items())
        # TODO : Store this in DB and use in analytics
  
    def preprocess_visual_scenes(self):
        self.visual_scenes =  sorted(self.original_visual_scenes.items())

    def preprocess_visual_captions(self):
        self.visual_captions =  sorted(self.original_visual_captions.items())
      
    def preprocess_visual_texts(self):
        visual_texts_across_timestamps = dict(sorted(self.original_visual_texts.items()))
        prev_texts: list = []

        timestamp_millis: int
        visual_texts_at_particular_timestamp: list
        for timestamp_millis, visual_texts_at_particular_timestamp in list(visual_texts_across_timestamps.items()):
            # The loop below is to check how much of this text resembling previous text
            num_of_matches_with_prev_texts: int = 0
            text: str
            for text in visual_texts_at_particular_timestamp:
                if text in prev_texts: num_of_matches_with_prev_texts += 1
            #  Delete text entry if there is not detected text
            if len(visual_texts_at_particular_timestamp) == 0: 
                del visual_texts_across_timestamps[timestamp_millis]
            # Delete text entry if the detected texts are too similar with the previous scene
            elif float(num_of_matches_with_prev_texts) > len(prev_texts)*self.text_similarity_score:
                del visual_texts_across_timestamps[timestamp_millis]
            else:
                prev_texts = visual_texts_at_particular_timestamp
      
        self.visual_texts = sorted(visual_texts_across_timestamps.items())

    def preprocess_transcript(self):
        transcript= dict()
        previous_millis: int = 0
        if "results" in self.original_transcript and "items" in self.original_transcript['results']:
            for item in self.original_transcript["results"]["items"]:
                if item['type'] == 'punctuation':
                    current_millis = previous_millis + 1 # Just add 1 millisecond to avoid this punctuation replaces the previous word.
                    transcript[current_millis] = item['alternatives'][0]['content']
                else:
                    try:
                        time_millis: int = int(float(item['start_time'])*1000) # In millisecond
                        content: str = ""
                        
                        if "speaker_label" in item:
                            match = re.search(r"spk_(\d+)", item['speaker_label'])
                            speaker_number = int(match.group(1)) + 1 # So that it starts from 1, not 0
                            content += f" Speaker {speaker_number} "
                        if "language_code" in item:
                            content += f"in {item['language_code']}"

                        content += f": {item['alternatives'][0]['content']}"

                        transcript[time_millis] = content
                        previous_millis = time_millis
                    except Exception as e:
                        logging.error("Error in transcribing") 
                        raise e

        self.transcript = sorted(transcript.items())

    def preprocess_celebrities(self):
        self.celebrities = sorted(self.original_celebrities.items())

    def preprocess_faces(self):
        self.faces = sorted(self.original_faces.items())
    
    def generate_visual_captions(self):
        def transform_captions(x):
            timestamp = round(x[0]/1000, 1) # Convert millis to second
            caption = x[1]
            return (timestamp, f"Caption:{caption}")
        captions = list(map(transform_captions, self.visual_captions))

        def transform_transcript(x):
            timestamp = round(x[0]/1000, 1) # Convert millis to second
            transcript = x[1]
            return (timestamp, f"Voice:{transcript}")
        transcript  = list(map(transform_transcript, self.transcript))

        # Combine all inputs
        combined_visual_captions = sorted( captions + transcript )
        
        combined_visual_captions = "\n".join(list(map(lambda x: f"{x[0]}:{x[1]}", combined_visual_captions)))
        
        self.combined_visual_captions = combined_visual_captions
      
    def generate_combined_video_script(self):
        def transform_objects(x):
            timestamp = round(x[0]/1000, 1) # Convert millis to second
            objects = ",".join(x[1])
            return (timestamp, f"Objects:{objects}")
        objects  = list(map(transform_objects, self.visual_objects))

        def transform_scenes(x):
            timestamp = round(x[0]/1000, 1) # Convert millis to second
            scene = x[1]
            return (timestamp, f"Scene:{scene}")
        scenes  = list(map(transform_scenes, self.visual_scenes))

        def transform_texts(x):
            timestamp = round(x[0]/1000, 1) # Convert millis to second
            texts = ",".join(x[1])
            return (timestamp, f"Texts:{texts}")
        visual_texts  = list(map(transform_texts, self.visual_texts))

        def transform_transcript(x):
            timestamp = round(x[0]/1000, 1) # Convert millis to second
            transcript = x[1]
            return (timestamp, f"Voice:{transcript}")
        transcript  = list(map(transform_transcript, self.transcript))

        def transform_celebrities(x):
            timestamp = round(x[0]/1000, 1) # Convert millis to second
            celebrities = ",".join([f"Celeb {(idx+1)}:{celeb_finding.display()}" for idx, celeb_finding in enumerate(x[1])])
            return (timestamp, f"Celebrities:{celebrities}")
        visual_celebrities = list(map(transform_celebrities, self.celebrities))

        def transform_faces(x):
            timestamp = round(x[0]/1000, 1) # Convert millis to second
            faces = ",".join([f"Face {(idx+1)}:{face_finding.display()}" for idx, face_finding in enumerate(x[1])])
            return (timestamp, f"Faces:{faces}")
        visual_faces = list(map(transform_faces, self.faces))
 
        # Combine all inputs
        combined_video_script = sorted( objects + scenes + visual_texts + transcript + visual_celebrities + visual_faces )
        
        combined_video_script = "\n".join(list(map(lambda x: f"{x[0]}:{x[1]}", combined_video_script)))
        
        self.combined_video_script = combined_video_script
        self.all_combined_video_script += combined_video_script
  
    def get_language_code(self):
        language_code: str = 'en'

        if transcription_enabled and self.transcription_job_name != "":
            get_transcription = self.transcribe_client.get_transcription_job(TranscriptionJobName=self.transcription_job_name)
        
            language_code_validity_duration_threshold: float = 2.0 # Only consider the language code as valid if the speech is longer than 2 seconds, otherwise it might be invalid data.
            
            if "LanguageCodes" in get_transcription["TranscriptionJob"] and get_transcription["TranscriptionJob"]["TranscriptionJobStatus"] == "COMPLETED":
                if len(get_transcription["TranscriptionJob"]["LanguageCodes"]) > 0:
                    if float(get_transcription["TranscriptionJob"]["LanguageCodes"][0]["DurationInSeconds"]) >= language_code_validity_duration_threshold:
                        language_code = get_transcription["TranscriptionJob"]["LanguageCodes"][0]["LanguageCode"]
                        if "-" in language_code: language_code = language_code.split("-")[0] # Get only the language code and ignore the dialect information
        
        self.language_code = language_code
        
        return language_code

    def prompt_translate(self):
        language_code = self.get_language_code() if self.language_code == "" else self.language_code

        if language_code == "en":
            return f"You are a native speaker of this language code '{language_code}' and your answer MUST be in '{language_code}'"
        else:
            return f"You are a native speaker of this language code '{language_code}' and your answer MUST be in '{language_code}', not 'en'"

    def generate_summary(self):
        system_prompt = "You are an expert video analyst who reads a Video Timeline and creates summary of the video.\n" \
                        "The Video Timeline is a text representation of a video.\n" \
                        "The Video Timeline contains the visual scenes, the visual texts, human voice, celebrities, and human faces in the video.\n" \
                        "Visual objects (objects) represents what objects are visible in the video at that second. This can be the objects seen in camera, or objects from a screen sharing, or any other visual scenarios.\n" \
                        "Visual scenes (scene) represents the description of how the video frame look like at that second.\n" \
                        "Visual texts (text) are the text visible in the video. It can be texts in real world objects as recorded in video camera, or those from screen sharing, or those from presentation recording, or those from news, movies, or others. \n" \
                        "Human voice (voice) is the transcription of the video.\n" \
                        "Celebrities (celebrity) provides information about the celebrity detected in the video at that second. It may also has information on where the face is located relative to the video frame size. The celebrity may not be speaking as he/she may just be portrayed. \n" \
                        "Human faces (face) lists the face seen in the video at that second. This may have information about the facial features and the face location relative to the video frame. \n" \
                        f"{self.prompt_translate()}\n"

        video_script_length = len(self.combined_video_script)
        prefilled_response = "Here is the summary of the video:"

        # When the video is short enough to fit into 1 chunk
        if video_script_length <= self.video_script_chunk_size_for_summary_generation:
            core_prompt = f"The VIDEO TIMELINE has format below.\n" \
                            "timestamp in seconds:scene / text / voice\n" \
                            "<Video Timeline>\n" \
                            f"{self.combined_video_script}\n" \
                            "</Video Timeline>\n"
          
            prompt = f"{core_prompt}\n\n" \
            "<Task>\n" \
            "Describe the summary of the video in paragraph format.\n" \
            "You can make reasonable extrapolation of the actual video given the Video Timeline.\n" \
            "DO NOT mention 'Video Timeline' or 'video timeline'.\n" \
            f"{self.prompt_translate()}\n" \
            "</Task>\n\n"

            self.video_rolling_summary = self.call_llm(system_prompt, prompt, prefilled_response, stop_sequences=["<Task>"])
        # When the video is long enough to be divided into multiple chunks to fit within LLM's context length
        else:
            number_of_chunks = math.ceil( (video_script_length + 1) / (self.video_script_chunk_size_for_summary_generation - self.video_script_chunk_overlap_for_summary_generation) )

            for chunk_number in range(0, number_of_chunks):
                is_last_chunk = (chunk_number == (number_of_chunks - 1))
                is_first_chunk = (chunk_number == 0)

                start = 0 if is_first_chunk else int(chunk_number*self.video_script_chunk_size_for_summary_generation - self.video_script_chunk_overlap_for_summary_generation)
                stop = video_script_length if is_last_chunk else (chunk_number+1)*self.video_script_chunk_size_for_summary_generation
                chunk_combined_video_script = self.combined_video_script[start:stop]
            
                # So long as this is not the first chunk, remove whatever before first \n since likely the chunk cutting is not done exactly at the \n
                if not is_first_chunk:
                    try:
                        chunk_combined_video_script = chunk_combined_video_script[chunk_combined_video_script.index("\n"):]
                    except:
                        pass
                    
                core_prompt = f"The VIDEO TIMELINE has format below.\n" \
                        "timestamp in milliseconds:scene / text / voice\n" \
                        "<Video Timeline>\n" \
                        f"{chunk_combined_video_script}\n" \
                        "</Video Timeline>\n"
                
                if is_last_chunk:
                    prompt = f"The video has {number_of_chunks} parts.\n\n" \
                    f"The below Video Timeline is only for the part {chunk_number+1} of the video, which is the LAST part.\n\n" \
                    f"{core_prompt}\n\n" \
                    "Below is the summary of all previous part/s of the video:\n\n" \
                    f"{self.video_rolling_summary}\n\n" \
                    "<Task>\n" \
                    "Describe the summary of the whole video in paragraph format.\n" \
                    "You can make reasonable extrapolation of the actual video given the Video Timeline.\n" \
                    "DO NOT mention 'Video Timeline' or 'video timeline'.\n" \
                    "Give the summary directly without any other sentence.\n" \
                    f"{self.prompt_translate()}\n" \
                    "</Task>\n\n"
                    
                    chunk_summary = self.call_llm(system_prompt, prompt, prefilled_response, stop_sequences=["<Task>"])
                    self.video_rolling_summary = chunk_summary
                elif is_first_chunk:
                    prompt = f"The video has {number_of_chunks} parts. The below Video Timeline is only for the first part.\n\n" \
                    f"{core_prompt}\n\n" \
                    "<Task>\n" \
                    "Describe the summary of the first part of the video in paragraph format.\n" \
                    "You can make reasonable extrapolation of the actual video given the Video Timeline.\n" \
                    "DO NOT mention 'Video Timeline' or 'video timeline'.\n" \
                    "Give the summary directly without any other sentence.\n" \
                    f"{self.prompt_translate()}\n" \
                    "</Task>\n\n"
                    
                    chunk_summary = self.call_llm(system_prompt, prompt, prefilled_response, stop_sequences=["<Task>"])
                    self.video_rolling_summary = chunk_summary
                else:
                    prompt = f"The video has {number_of_chunks} parts.\n\n" \
                    f"The below Video Timeline is only for part {chunk_number+1} of the video.\n\n" \
                    f"{core_prompt}\n\n" \
                    "Below is the summary of all previous part/s of the video:\n\n" \
                    f"{self.video_rolling_summary}\n\n" \
                    "<Task>\n" \
                    "Describe the summary of the video so far in paragraph format.\n" \
                    "In your summary, retain important details from the previous part/s summaries. Your summary MUST include the summary of all parts of the video so far.\n"\
                    "You can make reasonable extrapolation of the actual video given the Video Timeline.\n" \
                    "DO NOT mention 'Video Timeline' or 'video timeline'.\n" \
                    "Give the summary directly without any other sentence.\n" \
                    f"{self.prompt_translate()}\n" \
                    "</Task>\n\n"
                    
                    chunk_summary = self.call_llm(system_prompt, prompt, prefilled_response, stop_sequences=["<Task>"])
                    self.video_rolling_summary = chunk_summary

        return self.video_rolling_summary
    
    def extract_sentiment(self):
        system_prompt = "You are an expert video analyst who reads a Video Timeline and extract entities and their associated sentiment.\n" \
                        "The Video Timeline is a text representation of a video.\n" \
                        "The Video Timeline contains the visual scenes, the visual objects, visual texts, human voice, celebrities, and human faces in the video.\n" \
                        "Visual objects (objects) represents what objects are visible in the video at that second. This can be the objects seen in camera, or objects from a screen sharing, or any other visual scenarios.\n" \
                        "Visual scenes (scene) represents the description of how the video frame look like at that second.\n" \
                        "Visual texts (text) are the text visible in the video. It can be texts in real world objects as recorded in video camera, or those from screen sharing, or those from presentation recording, or those from news, movies, or others. \n" \
                        "Human voice (voice) is the transcription of the video.\n" \
                        "Celebrities (celebrity) provides information about the celebrity detected in the video at that second. It may also has information on where the face is located relative to the video frame size. The celebrity may not be speaking as he/she may just be portrayed. \n" \
                        "Human faces (face) lists the face seen in the video at that second. This may have information about the facial features and the face location relative to the video frame. \n"
                        
        video_script_length = len(self.combined_video_script)

        prefilled_response = "Here are the entities I extracted:"

        # When the video is short enough to fit into 1 chunk
        if video_script_length <= self.video_script_chunk_size_for_entities_extraction:
            core_prompt = f"The Video Timeline has a format below.\n" \
                            "timestamp in seconds:scene / text / voice\n" \
                            "<Video Timeline>\n" \
                            f"{self.combined_video_script}\n" \
                            "</Video Timeline>\n"
          
            prompt = f"{core_prompt}\n\n" \
            f"To help you, here is the summary of the whole video.\n\n{self.video_rolling_summary}\n\n" \
            "<Task>\n" \
            "Now your job is to infer and list the entities, their sentiment [positive, negative, mixed, neutral], and the sentiment's reason.\n" \
            "You will never see the video. This video timeline is the best you get. You can make reasonable extrapolation of the actual video given the Video Timeline.\n" \
            "Entities can be a person, company, country, concept, brand, or anything where audience may be interested in knowing the trend.\n" \
            "You MUST ONLY list important entities of interest, not every entity you found.\n" \
            "For person or celebrity or individual, DO NOT give sentiment rating. Put N/A for the sentiment and reason fields.\n" \
            "Sentiment's reason MUST justify the sentiment. For no meaningful reason, just put N/A for the sentiment's reason.\n" \
            "Each row of your answer MUST be of this format entity|sentiment|sentiment's reason. Follow the below example.\n\n" \
            "Entities:\n" \
            "mathematic|negative|The kid interviewed in the video seems to be really afraid of mathematics as his grade is always struggling.\n" \
            "Rudy Donna|N/A|Rudy Donna is the interviewee's friend. No sentiment score is provided for person/individual.\n" \
            "teacher|positive|Despite the kid having not so good grades, he seems to like all his teachers in school as they are all patient.\n" \
            "extracurricular activities|neutral|N/A.\n" \
            "examination|mixed|While the interviewee dreads examination, he likes the challenge of it.\n\n" \
            "STRICTLY FOLLOW the format above. DO NOT mention Video Timeline or video timeline.\n" \
            "</Task>\n\n"
          
            self.video_rolling_sentiment = self.call_llm(system_prompt, prompt, prefilled_response, temperature=0.1, stop_sequences=["<Task>"])
        else:
            number_of_chunks = math.ceil( (video_script_length + 1) / (self.video_script_chunk_size_for_entities_extraction - self.video_script_chunk_overlap_for_entities_extraction) )
            
            for chunk_number in range(0, number_of_chunks):
                is_last_chunk = (chunk_number == (number_of_chunks - 1))
                is_first_chunk = (chunk_number == 0)
                start = 0 if is_first_chunk else int(chunk_number*self.video_script_chunk_size_for_entities_extraction - self.video_script_chunk_overlap_for_entities_extraction)
                stop = video_script_length if is_last_chunk else (chunk_number+1)*self.video_script_chunk_size_for_entities_extraction
                chunk_combined_video_script = self.combined_video_script[start:stop]
            
                # So long as this is not the first chunk, remove whatever before first \n since likely the chunk cutting is not done exactly at the \n
                if not is_first_chunk:
                    try:
                        chunk_combined_video_script = chunk_combined_video_script[chunk_combined_video_script.index("\n"):]
                    except:
                        pass
                    
                core_prompt = f"The VIDEO TIMELINE has format below.\n" \
                        "timestamp in seconds:scene / text / voice\n" \
                        "<Video Timeline>\n" \
                        f"{chunk_combined_video_script}\n" \
                        "</Video Timeline>\n"
                
                if is_last_chunk:
                    prompt = f"The video has {number_of_chunks} parts. The below Video Timeline is only for part {chunk_number+1} of the video, which is the LAST part.\n\n" \
                    f"{core_prompt}\n\n" \
                    "Below are the entities, sentiment, and reason you extracted from the previous part/s of the video.\n\n" \
                    f"Entities:\n{self.video_rolling_sentiment}\n\n" \
                    f"To help you, here is the summary of the whole video.\n\n{self.video_rolling_summary}\n\n" \
                    "<Task>\n" \
                    "Now your job is to infer and list the entities, their sentiment [positive, negative, mixed, neutral], and the sentiment's reason.\n" \
                    "You will never see the video. This video timeline is the best you get. You can make reasonable extrapolation of the actual video given the Video Timeline.\n" \
                    "Entities can be a person, company, country, concept, brand, or anything where audience may be interested in knowing the trend.\n" \
                    "You MUST ONLY list important entities of interest, not every entity you found.\n" \
                    "For person or individual, DO NOT give sentiment rating. Put N/A for the sentiment and reason fields.\n" \
                    "Sentiment's reason MUST justify the sentiment. For no meaningful reason, just put N/A for the sentiment's reason.\n" \
                    "Each row of your answer MUST be of this format entity|sentiment|sentiment's reason. Follow the below example.\n\n" \
                    "Entities:\n" \
                    "mathematic|negative|The kid interviewed in the video seems to be really afraid of mathematics as his grade is always struggling.\n" \
                    "Rudy Donna|N/A|Rudy Donna is the interviewee's friend. No sentiment score is provided for person/individual.\n" \
                    "teacher|positive|Despite the kid having not so good grades, he seems to like all his teachers in school as they are all patient.\n" \
                    "extracurricular activities|neutral|N/A.\n" \
                    "examination|mixed|While the interviewee dreads examination, he likes the challenge of it.\n\n" \
                    "STRICTLY FOLLOW the format above. DO NOT mention Video Timeline or video timeline.\n" \
                    "Your answer should include entities found from previous part/s as well. DO NOT duplicate entities.\n" \
                    "</Task>\n\n"
                    
                    chunk_sentiment = self.call_llm(system_prompt, prompt, prefilled_response, temperature=0.01, stop_sequences=["<Task>"])
                    self.video_rolling_sentiment = chunk_sentiment
                elif is_first_chunk:
                    prompt = f"The video has {number_of_chunks} parts. The below Video Timeline is only for the first part.\n\n" \
                    f"{core_prompt}\n\n" \
                    f"To help you, here is the summary of the whole video.\n\n{self.video_rolling_summary}\n\n" \
                    "<Task>\n" \
                    "Now your job is to infer and list the entities, their sentiment [positive, negative, mixed, neutral], and the sentiment's reason.\n" \
                    "You will never see the video. This video timeline is the best you get. You can make reasonable extrapolation of the actual video given the Video Timeline.\n" \
                    "Entities can be a person, company, country, concept, brand, or anything where audience may be interested in knowing the trend.\n" \
                    "You MUST ONLY list important entities of interest, not every entity you found.\n" \
                    "For person or individual, DO NOT give sentiment rating. Put N/A for the sentiment and reason fields.\n" \
                    "Sentiment's reason MUST justify the sentiment. For no meaningful reason, just put N/A for the sentiment's reason.\n" \
                    "Each row of your answer MUST be of this format entity|sentiment|sentiment's reason. Follow the below example.\n\n" \
                    "Entities:\n" \
                    "mathematic|negative|The kid interviewed in the video seems to be really afraid of mathematics as his grade is always struggling.\n" \
                    "Rudy Donna|N/A|Rudy Donna is the interviewee's friend. No sentiment score is provided for person/individual.\n" \
                    "teacher|positive|Despite the kid having not so good grades, he seems to like all his teachers in school as they are all patient.\n" \
                    "extracurricular activities|neutral|N/A.\n" \
                    "examination|mixed|While the interviewee dreads examination, he likes the challenge of it.\n\n" \
                    "STRICTLY FOLLOW the format above. DO NOT mention Video Timeline or video timeline.\n" \
                    "I know you need all parts of the video to come with the entity list. Therefore, for now you only need to give an INTERMEDIATE results by listing the entities you have in this first part of the video.\n" \
                    "</Task>\n\n"
                    
                    chunk_sentiment = self.call_llm(system_prompt, prompt, prefilled_response, temperature=0.01, stop_sequences=["<Task>"])
                    self.video_rolling_sentiment = chunk_sentiment
                else:
                    prompt = f"The video has {number_of_chunks} parts. The below Video Timeline is only for part {chunk_number+1} of the video.\n\n" \
                    f"{core_prompt}\n\n" \
                    "Below are the entities, sentiment, and reason you extracted from the previous part/s of the video.\n\n" \
                    f"Entities:\n{self.video_rolling_sentiment}\n\n" \
                    f"To help you, here is the summary of the whole video.\n\n{self.video_rolling_summary}\n\n" \
                    "<Task>\n" \
                    "Now your job is to infer and list the entities, their sentiment [positive, negative, mixed, neutral], and the sentiment's reason.\n" \
                    "You will never see the video. This video timeline is the best you get. You can make reasonable extrapolation of the actual video given the Video Timeline.\n" \
                    "Entities can be a person, company, country, concept, brand, or anything where audience may be interested in knowing the trend.\n" \
                    "You MUST ONLY list important entities of interest, not every entity you found.\n" \
                    "For person or individual, DO NOT give sentiment rating. Put N/A for the sentiment and reason fields.\n" \
                    "Sentiment's reason MUST justify the sentiment. For no meaningful reason, just put N/A for the sentiment's reason.\n" \
                    "Each row of your answer MUST be of this format entity|sentiment|sentiment's reason. Follow the below example.\n\n" \
                    "Entities:\n" \
                    "mathematic|negative|The kid interviewed in the video seems to be really afraid of mathematics as his grade is always struggling.\n" \
                    "Rudy Donna|N/A|Rudy Donna is the interviewee's friend. No sentiment score is provided for person/individual.\n" \
                    "teacher|positive|Despite the kid having not so good grades, he seems to like all his teachers in school as they are all patient.\n" \
                    "extracurricular activities|neutral|N/A.\n" \
                    "examination|mixed|While the interviewee dreads examination, he likes the challenge of it.\n\n" \
                    "STRICTLY FOLLOW the format above. DO NOT mention Video Timeline or video timeline.\n" \
                    "I know you need all parts of the video to come with the entity list. Therefore, for now you only need to give an INTERMEDIATE results by listing the entities you have so far. DO NOT duplicate entities.\n" \
                    "</Task>\n\n"
                    
                    chunk_sentiment = self.call_llm(system_prompt, prompt, prefilled_response, temperature=0.01, stop_sequences=["<Task>"])
                    self.video_rolling_sentiment = chunk_sentiment
                
        return self.video_rolling_sentiment
    
    def store_summary_result(self):
        # Store summary in S3
        self.s3_client.put_object(
            Body=self.summary, 
            Bucket=self.bucket_name, 
            Key=f"{self.summary_folder}/{self.video_path}.txt"
        )

        summary_embedding = self.call_embedding_llm(self.summary[:self.embedding_storage_chunk_size])

        # Store summary in database
        update_stmt = (
            update(self.Videos).
            where(self.Videos.name == self.video_path).
            values(summary = self.summary, summary_embedding = summary_embedding)
        )
        
        session.execute(update_stmt)
        session.commit()

    def store_sentiment_result(self):
        # Extract entities and sentiment from the string
        entities_dict: dict[str, dict[str, str]] = {}
        entity_regex = r"\n*([^|\n]+?)\|\s*(positive|negative|neutral|mixed|N\/A)\s*\|([^|\n]+?)\n"
        for match in re.finditer(entity_regex, self.entities):
            entity = match.group(1).strip()
            sentiment = match.group(2)
            reason = match.group(3)
            entities_dict[entity] = {
                "sentiment": sentiment,
                "reason": reason
            }

        self.s3_client.put_object(
            Body="\n".join(f"{e}|{s['sentiment']}|{s['reason']}" for e, s in entities_dict.items()), 
            Bucket=self.bucket_name, 
            Key=f"{self.entity_sentiment_folder}/{self.video_path}.txt"
        )

        entities: list[self.Entities] = []
        for entity, value in entities_dict.items():
            # Store entity in database
            entities.append(self.Entities(
                name=entity,
                sentiment=value['sentiment'],
                reason=value['reason'],
                video_name=self.video_path
            ))

        # Store into database
        session.add_all(entities)
        session.commit()
        
    def store_video_script_result(self):
        self.s3_client.put_object(
            Body=self.video_script, 
            Bucket=self.bucket_name, 
            Key=f"{self.video_script_folder}/{self.video_path}.txt"
        )

        # Chunking the video script for storage in DB while converting them to embedding
        video_script_length = len(self.video_script)
        number_of_chunks = math.ceil( (video_script_length + 1) / self.embedding_storage_chunk_size)

        chunks: list[self.Contents] = []
        for chunk_number in range(0, number_of_chunks):
            is_last_chunk = (chunk_number == (number_of_chunks - 1))
            is_first_chunk = (chunk_number == 0)

            start = 0 if is_first_chunk else int(chunk_number*self.embedding_storage_chunk_size)
            stop = video_script_length if is_last_chunk else (chunk_number+1)*self.embedding_storage_chunk_size
            chunk_string = self.video_script[start:stop]
        
            # So long as this is not the first chunk, remove whatever before first \n since likely the chunk cutting is not done exactly at the \n
            if not is_first_chunk:
                try:
                    chunk_string = chunk_string[chunk_string.index("\n"):] 
                except:
                    pass
            
            # Get the embedding for the chunk
            chunk_embedding = self.call_embedding_llm(chunk_string)
            
            # Create database object
            chunks.append(self.Contents(
                chunk=chunk_string,
                chunk_embedding=chunk_embedding,
                video_name=self.video_path
            ))

        # Store in database
        session.add_all(chunks)
        session.commit()
    
    def store_video_visual_captions(self):
        self.s3_client.put_object(
            Body=self.combined_visual_captions, 
            Bucket=self.bucket_name, 
            Key=f"{self.video_caption_folder}/{self.video_path}.txt"
        )

    def run(self):
        self.preprocess_visual_scenes()
        self.preprocess_visual_captions()
        self.preprocess_visual_texts()
        self.preprocess_transcript()
        self.preprocess_celebrities()
        self.preprocess_faces()

        self.generate_combined_video_script()
        self.generate_visual_captions()

        self.summary = self.generate_summary()
        self.entities = self.extract_sentiment()
        self.video_script = self.all_combined_video_script
    
    def store(self):
        self.store_video_visual_captions()
        self.store_video_script_result()
        self.store_summary_result()
        self.store_sentiment_result()


class VideoAnalyzerBedrock(VideoAnalyzer):    
    def __init__(self, 
        model_name: str,
        embedding_model_name: str,
        bucket_name: str,
        video_name: str, 
        video_path: str, 
        visual_objects: dict[int, list[str]],
        visual_scenes: dict[int, str], 
        visual_captions: dict[int, str],
        visual_texts: dict[int, list[str]], 
        transcript: dict,
        celebrities: dict[int, list[str]],
        faces: dict[int, list[str]],
        summary_folder: str,
        entity_sentiment_folder: str,
        video_script_folder: str,
        transcription_job_name: str
        ):
        super().__init__(bucket_name, video_name, video_path, visual_objects, visual_scenes, visual_captions, visual_texts, transcript, celebrities, faces,summary_folder, entity_sentiment_folder, video_script_folder, transcription_job_name)
        
        config = Config(read_timeout=1000) # Extends botocore read timeout to 1000 seconds
        self.bedrock_client = boto3.client(service_name="bedrock-runtime", config=config)

        self.model_name = model_name
        self.embedding_model_name = embedding_model_name
        self.llm_parameters = {
            "anthropic_version": "bedrock-2023-05-31",    
            "max_tokens": 2000,
            "temperature": 0.7,
            "top_k": 10,
            "stop_sequences": []
        }
    
    def call_llm(self, system_prompt: str, prompt: str, prefilled_response: str, temperature=None, top_k=None, stop_sequences=[]) -> str:
        self.llm_parameters["system"] = system_prompt
        self.llm_parameters["messages"] = [
            {
                "role": "user",
                "content":  prompt
            },
            { "role": "assistant", "content": prefilled_response},
        ]
        if temperature is not None:
            self.llm_parameters['temperature'] = temperature
        if top_k is not None:
            self.llm_parameters['top_k'] = top_k
        if stop_sequences is not None:
            self.llm_parameters['stop_sequences'] += stop_sequences
        
        encoded_input = json.dumps(self.llm_parameters).encode("utf-8")
        call_done = False
        while(not call_done):
            try:
                bedrock_response = self.bedrock_client.invoke_model(body=encoded_input, modelId=self.model_name)
                call_done = True
            except self.bedrock_client.exceptions.ThrottlingException as e:
                logging.warning("Amazon Bedrock throttling exception")
                time.sleep(60)
            except Exception as e:
                logging.error(f"Error calling LLM: {str(e)}")
                raise e

        response: str = json.loads(bedrock_response.get("body").read())["content"][0]["text"]
        return response
    
    def call_embedding_llm(self, document):
        # Get summary embedding
        body = json.dumps({
            "texts":[document],
            "input_type": "search_document",
        })
        call_done = False
        while(not call_done):
            try:
                response = self.bedrock_client.invoke_model(body=body, modelId=self.embedding_model_name)
                call_done = True
            except self.bedrock_client.exceptions.ThrottlingException:
                logging.warning("Amazon Bedrock throttling exception")
                time.sleep(60)
            except Exception as e:
                logging.error(f"Error calling embedding LLM: {str(e)}")
                raise e

        # Disabling semgrep rule for checking data size to be loaded to JSON as the source is from Amazon Bedrock
        # nosemgrep: python.aws-lambda.deserialization.tainted-json-aws-lambda.tainted-json-aws-lambda
        embedding = json.loads(response.get("body").read().decode())["embeddings"][0] #["embedding"]
        return embedding
