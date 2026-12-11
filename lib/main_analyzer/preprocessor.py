# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Video preprocessing: Rekognition labels, Transcribe output and frame-level VQA with Amazon Bedrock."""
import os, time, json, copy, re, io
from abc import ABC, abstractmethod
from typing import Union
import concurrent.futures
from multiprocessing import Pool
import logging

import boto3
from botocore.config import Config
import cv2
from PIL import Image

from findings import CelebrityFinding, FaceFinding, ObjectFinding
from settings import ssm, ssm_parameter_name, label_detection_enabled, transcription_enabled


class FrameFailed:
    """The result of a frame whose worker raised."""
    def __init__(self, error):
        self.error = error


# Errors that every frame would hit (no model access, a missing permission, bad credentials).
SYSTEMIC_ERROR_CODES = {"AccessDeniedException", "AccessDenied", "UnrecognizedClientException", "ExpiredTokenException"}
# With this many frames all failing, the cause is not the frames themselves.
MIN_FRAMES_FOR_SYSTEMIC_FAILURE = 3


def skip_failed_frame(worker):
    """Wrap a per-frame worker so that one bad frame is logged and skipped instead of failing the whole video."""
    def run(frame):
        try:
            return worker(frame)
        except Exception as error:
            logging.exception("Skipping a frame after an error")
            return FrameFailed(error)
    return run


def _is_systemic(error):
    response = getattr(error, "response", None)
    if not isinstance(response, dict):
        return False
    return (response.get("Error") or {}).get("Code") in SYSTEMIC_ERROR_CODES


def process_frames(executor, worker, frames, what, required=True):
    """Run worker on every frame, skipping frames that fail. If every frame fails and the cause is not the
    frames (an access error, or several frames all failing), a required step stops the analysis instead of
    reporting success with nothing extracted, and an optional step logs it and the analysis goes on.
    One or two frames that fail on their own are only skipped."""
    results = list(executor.map(skip_failed_frame(worker), frames))
    failures = [result for result in results if isinstance(result, FrameFailed)]
    if results and len(failures) == len(results) and (
            len(results) >= MIN_FRAMES_FOR_SYSTEMIC_FAILURE or all(_is_systemic(f.error) for f in failures)):
        message = f"{what} failed for all {len(results)} frames; see the errors logged above"
        if required:
            raise RuntimeError(message)
        logging.error("%s. Continuing without it.", message)
    return results


class VideoPreprocessor(ABC):
    s3_client = boto3.client("s3")
    transcribe_client = boto3.client("transcribe")
    # Many frames are sent at once, so let the client back off and retry when Rekognition throttles.
    rekognition_client = boto3.client("rekognition", config=Config(retries={"max_attempts": 10, "mode": "adaptive"}))
    bedrock_agent_client = boto3.client('bedrock-agent')
    
    def __init__(self, 
        label_detection_job_id: str,
        transcription_job_name: str,
        bucket_name: str,
        video_s3_path: str,
        video_transcript_s3_path: str,
        frame_interval: str):

        self.label_detection_job_id: str = label_detection_job_id
        self.transcription_job_name: str = transcription_job_name
        self.bucket_name: str = bucket_name
        self.video_s3_path: str = video_s3_path
        self.video_transcript_s3_path: str = video_transcript_s3_path
        self.video_duration_seconds: float  = 0.0
        self.video_duration_millis: int = 0
        self.visual_objects: dict[int, list[ObjectFinding]] = {}
        self.visual_scenes: dict[int, str] = {}
        self.visual_captions: dict[int, str] = {}
        self.visual_texts: dict[int, list[str]] = {}
        self.transcript: dict = {}
        self.celebrities: dict[int, list[CelebrityFinding]] = {}
        self.faces: dict[int, list[FaceFinding]] = {}
        self.person_timestamps_millis: list[int] = []
        self.text_timestamps_millis: list[int] = []
        self.frame_interval: int = int(frame_interval) # Millisecond
        self.frame_interval_tolerance: int = int(0.25*self.frame_interval) # In millisecond. This means, any frame located within this tolerance in the timeline will be considered the same as the main frame being taken at regular interval
        self.frame_dim_for_vqa: tuple(int) = (512, 512)
        self.video_filename = ""
        self.frame_bytes: list[list[Union[int, bytes]]] = []
        self.person_frame_bytes: list[list[Union[int, bytes]]] = []
        self.parallel_degree = os.cpu_count()
        self.visual_extraction_prompt_id: str = ""
        self.visual_extraction_prompt_variant_name: str = ""
        self.visual_extraction_prompt_version: str = ""
        self.visual_extraction_prompt_template: dict = {}
    
    @abstractmethod
    def call_vqa(self, image_data: str) ->str:
        pass

    def retrieve_config(self):
        response = ssm.get_parameter(Name=ssm_parameter_name)
        config = json.loads(response['Parameter']['Value'])
        
        # Extract prompt configuration
        prompt_config = config.get('visual_extraction_prompt')
        if not prompt_config:
            raise Exception("Prompt configuration not found in parameter store")
        
        self.visual_extraction_prompt_id = prompt_config.get('prompt_id')
        self.visual_extraction_prompt_variant_name = prompt_config.get('variant_name')
        self.visual_extraction_prompt_version = prompt_config.get('version_id')
    
    def retrieve_prompts(self):
        visual_extraction_prompt_variants = self.bedrock_agent_client.get_prompt(
            promptIdentifier=self.visual_extraction_prompt_id,
            promptVersion=self.visual_extraction_prompt_version
        )['variants']
        for variant in visual_extraction_prompt_variants:
            if variant['name'] == self.visual_extraction_prompt_variant_name:
                self.visual_extraction_prompt_template = variant['templateConfiguration']

    def wait_for_rekognition_label_detection(self, sort_by):
        get_object_detection = self.rekognition_client.get_label_detection(JobId=self.label_detection_job_id, SortBy=sort_by)
        while(get_object_detection['JobStatus'] == 'IN_PROGRESS'):
            time.sleep(5)
            get_object_detection = self.rekognition_client.get_label_detection(JobId=self.label_detection_job_id, SortBy=sort_by)

    def wait_for_transcription_job(self):
        get_transcription = self.transcribe_client.get_transcription_job(TranscriptionJobName=self.transcription_job_name)
        job_status = get_transcription["TranscriptionJob"]["TranscriptionJobStatus"]
        while(job_status == 'IN_PROGRESS' or job_status == "QUEUED"):
            time.sleep(5)
            get_transcription = self.transcribe_client.get_transcription_job(TranscriptionJobName=self.transcription_job_name)
            job_status = get_transcription["TranscriptionJob"]["TranscriptionJobStatus"]
    
    def extract_visual_objects(self, get_object_detection_result: dict):
        person_timestamps_seconds: list(int) = []
        label: dict
        for label in get_object_detection_result['Labels']:
            objects_at_this_timestamp: list = []
            timestamp_millis: int = int(label['Timestamp'])
            timestamp_second: int = round(timestamp_millis/1000, 1)

            # If this timestamp millis is already in self.visual_objects dictionary, then use it and append. Otherwise, add a new key to the dict.
            if timestamp_millis in self.visual_objects:
                objects_at_this_timestamp = self.visual_objects[timestamp_millis]
            else:
                self.visual_objects[timestamp_millis] = objects_at_this_timestamp

            object_name: str = label['Label']['Name']
            confidence: float = label['Label']['Confidence']

            # If this is a Person object, then register this into the timestamp list for face detection.
            if object_name == "Person" and confidence >= FaceFinding.face_detection_confidence_threshold:
                self.person_timestamps_millis.append(timestamp_millis)
                person_timestamps_seconds.append(timestamp_second)
            
            if object_name == "Text":
                self.text_timestamps_millis.append(timestamp_millis)

            if object_name not in [object_finding.label for object_finding in objects_at_this_timestamp]:
                # Append the object name to the list of objects for timestamp second
                object_finding = ObjectFinding(label=object_name, confidence_score=confidence)
                objects_at_this_timestamp.append(object_finding)
  
    def iterate_object_detection_result(self):
        get_object_detection_result: dict = self.rekognition_client.get_label_detection(
            JobId=self.label_detection_job_id,
            MaxResults=1000,
            SortBy='TIMESTAMP'
        )

        if get_object_detection_result["JobStatus"] == "FAILED": return # In case the job failed, just skip this channel.

        self.video_duration_millis = int(get_object_detection_result["VideoMetadata"]["DurationMillis"])
        self.video_duration_seconds = self.video_duration_millis/1000

        # Extract visual scenes and populate self.visual_objects
        self.extract_visual_objects(get_object_detection_result)

        # In case results is large, iterate the next pages until no more page left.
        while("NextToken" in get_object_detection_result):
            get_object_detection_result: dict = self.rekognition_client.get_label_detection(
                JobId=self.label_detection_job_id,
                MaxResults=1000,
                NextToken=get_object_detection_result["NextToken"],
                SortBy='TIMESTAMP'  # the default is NAME, which would reorder the later pages
            )
            self.extract_visual_objects(get_object_detection_result)

    def fetch_transcription(self) -> dict:
        get_transcription = self.transcribe_client.get_transcription_job(TranscriptionJobName=self.transcription_job_name)
        if get_transcription["TranscriptionJob"]["TranscriptionJobStatus"] == "FAILED": return # In case the job failed, just skip this channel.

        video_transcription_file: dict = self.s3_client.get_object(Bucket=self.bucket_name, Key=self.video_transcript_s3_path)
        self.transcript = json.loads(video_transcription_file['Body'].read().decode('utf-8'))

    def download_video_and_load_metadata(self):
        filename: str = os.path.basename(self.video_s3_path)
        self.s3_client.download_file(self.bucket_name, self.video_s3_path, filename)
        self.video_filename = filename
        video: cv2.VideoCapture = cv2.VideoCapture(self.video_filename)
        frame_count = video.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = video.get(cv2.CAP_PROP_FPS)
        self.video_duration_seconds = float(frame_count/fps)
        self.video_duration_millis = int(self.video_duration_seconds*1000)

    def load_video(self, filename) -> cv2.VideoCapture:
        video: cv2.VideoCapture = cv2.VideoCapture(filename)
        return video
    
    def _detect_faces_and_celebrities_at_timestamp(self, timestamp_data):
        timestamp_millis: int = timestamp_data[0]
        image: bytes = timestamp_data[1]

        # Call Rekognition to detect celebrity
        recognize_celebrity_response: dict = self.rekognition_client.recognize_celebrities(Image={'Bytes': image})
        celebrity_findings: list[dict] = recognize_celebrity_response["CelebrityFaces"]
        unrecognized_faces: list[dict] = recognize_celebrity_response["UnrecognizedFaces"]
        
        # Parse Rekognition celebrity detection data and add to dictionary as appropriate
        # Keep only the matches above the threshold, and no entry at all when none is, so the
        # timeline gets no empty "Celebrities:" line.
        confident_celebrities = [
            CelebrityFinding(celebrity_finding_dict) for celebrity_finding_dict in celebrity_findings
            if int(celebrity_finding_dict["MatchConfidence"]) >= CelebrityFinding.celebrity_match_confidence_threshold
        ]
        if confident_celebrities:
            self.celebrities.setdefault(timestamp_millis, []).extend(confident_celebrities)

        # Only call the detect face APU if there are other faces beside the recognized celebrity in this frame
        # This also applies when there is 0 celebrity detected, but there are more faces in the frame.
        if len(unrecognized_faces) == 0: return None

        # Call Rekognition to detect faces
        face_findings: dict = self.rekognition_client.detect_faces(Image={'Bytes': image}, Attributes=['ALL'])['FaceDetails']

        if len(face_findings) == 0: return None

        faces_at_this_timestamp = list(self.faces.get(timestamp_millis, []))
        face_finding_dict: dict
        for face_finding_dict in face_findings:
            if int(face_finding_dict["Confidence"]) < FaceFinding.face_detection_confidence_threshold : continue
            face_finding = FaceFinding(face_finding_dict)

            # The below code checks if this face is already captured as celebrity by checking the bounding box for the detected celebrities at this frame
            face_found_in_celebrities_list = False
            if timestamp_millis in self.celebrities:
                for celebrity_finding in self.celebrities[timestamp_millis]:
                    if celebrity_finding.is_matching_face(face_finding.top, face_finding.left, face_finding.height, face_finding.width): 
                        face_found_in_celebrities_list = True

            # Only add if the face is not found in the celebrity list
            if not face_found_in_celebrities_list:
                # Only add if there is no other face with similar age range at the same millisecond.
                if not face_finding.is_duplicate(faces_at_this_timestamp):
                    faces_at_this_timestamp.append(face_finding)

        # No entry when every face was filtered out, so the timeline gets no empty "Faces:" line.
        if faces_at_this_timestamp:
            self.faces[timestamp_millis] = faces_at_this_timestamp

    def detect_faces_and_celebrities(self):
        if len(self.person_timestamps_millis) == 0:
            logging.warning("detect_faces_and_celebrities may be called before objects detection, which caused 0 'person' result")
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.parallel_degree*15) as executor:
            process_frames(executor, self._detect_faces_and_celebrities_at_timestamp, self.person_frame_bytes, "Face and celebrity detection",
                           required=False)

    def _extract_frame(self, timestamp_millis):
        logging.info(f"Extracting frame at timestamp: {timestamp_millis}")
        video = self.load_video(self.video_filename)
        video.set(cv2.CAP_PROP_POS_MSEC, int(timestamp_millis))
        success, frame = video.read()
        video.release()
        if success:
            # Resize frame to 512 x 512 px
            dim = self.frame_dim_for_vqa
            # This may fail if the frame is empty. Just skip the frame if so.
            try:
                frame = cv2.resize(frame, dim, interpolation = cv2.INTER_AREA)
            except:
                return None
        
            image_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # OpenCV frames are BGR
            io_stream = io.BytesIO()
            image_pil.save(io_stream, format='JPEG')
            image = io_stream.getvalue()
            return [timestamp_millis, image]
        return None

    def extract_frames(self):
        # Create a list containing milliseconds where frame should be extracted from the video, according to the interval.
        # This may look like [0, 1000, 2000, 3000]
        regular_timestamps_millis = list(range(0, self.video_duration_millis, self.frame_interval))

        # Remove duplicate text_timestamp_millis timestamps (too close to each other) as compared to regular_timestamp_millis
        # For example, if Amazon Rekognition detects text at millisecond 2103, and there is already regular frame interval to be extracted at 2000 with tolerance of 250 millisecond, then this 2103 timestamp will be ignored assuming the text will be captured at 2000.
        text_timestamps_millis = []
        for t in self.text_timestamps_millis:
            include = True
            for r in regular_timestamps_millis:
                if abs(t-r) < self.frame_interval_tolerance:
                    include = False
                    break
            if include:
                text_timestamps_millis.append(t)

        text_timestamps_millis =  list(filter(lambda t: t is not None, text_timestamps_millis))

        regular_and_text_timestamps_millis = regular_timestamps_millis + text_timestamps_millis

        # Remove duplicate person_timestamps_millis timestamps (too close to each other) as compared to regular_and_text_timestamp_millis
        # For example, if Amazon Rekognition detects a person at millisecond 2789, and there is already regular frame interval to be extracted at 3000 with tolerance of 250 millisecond, then this 2789 timestamp will be ignored assuming the person will be captured at 3000.
        person_timestamps_millis = []
        person_timestamp_millis_joined_with_regular = []
        for t in self.person_timestamps_millis:
            include = True
            for r in regular_and_text_timestamps_millis:
                if abs(t-r) < self.frame_interval_tolerance:
                    include = False
                    person_timestamp_millis_joined_with_regular.append(r)
                    break
            if include:
                person_timestamps_millis.append(t)

        person_timestamps_millis =  list(filter(lambda t: t is not None, person_timestamps_millis))

        with Pool(self.parallel_degree) as p:
            self.frame_bytes = list(p.map(self._extract_frame, regular_and_text_timestamps_millis))
        self.frame_bytes = list(filter(lambda f: f is not None, self.frame_bytes))

        with Pool(self.parallel_degree) as p:
            self.person_frame_bytes = list(p.map(self._extract_frame, person_timestamps_millis))
        self.person_frame_bytes = list(filter(lambda f: f is not None, self.person_frame_bytes))
        
        self.person_frame_bytes = self.person_frame_bytes + list(filter(lambda f: f[0] in person_timestamp_millis_joined_with_regular, self.frame_bytes))
 
    def _extract_scene_from_vqa(self, frame_info: list[Union[int, bytes]]):
        timestamp_millis = frame_info[0]
        image = frame_info[1]

        logging.info(f"Extracting scene from VQA at timestamp: {timestamp_millis}")

        try:
            vqa_response = self.call_vqa(image_data=image)
        except Exception as e:
            logging.error(f"Error in extracting information for frame at timestamp: {timestamp_millis}")
            logging.error(e)
            raise e

        # Sometimes the response might be censored due to false positive of inappropriate content. When that happens, just skip this frame.
        pattern = r'"scene"\s*:\s*"(.+?)".*?"caption"\s*:\s*"(.+?)".*?"text"\s*:\s*\[(.*?)\]'
        match = re.search(pattern, vqa_response, re.DOTALL)

        if match:
            scene = match.group(1)
            caption = match.group(2)
            text = match.group(3)
            self.visual_scenes[timestamp_millis] = scene
            if len(text) > 0:
                self.visual_texts[timestamp_millis] = [t.strip().strip("\"") for t in text.replace("\n","").split(",")]
            self.visual_captions[timestamp_millis] = caption

    def extract_scenes_from_vqa(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.parallel_degree*15) as executor:
            process_frames(executor, self._extract_scene_from_vqa, self.frame_bytes, "Scene extraction")
    
    def wait_for_dependencies(self):
        if label_detection_enabled:
            self.wait_for_rekognition_label_detection(sort_by="TIMESTAMP")
        if transcription_enabled:
            self.wait_for_transcription_job()

    def run(self):
        self.retrieve_config()
        self.retrieve_prompts()
        self.download_video_and_load_metadata()
        if label_detection_enabled:
            self.iterate_object_detection_result()
        self.extract_frames()
        if label_detection_enabled:
            self.detect_faces_and_celebrities()
        self.extract_scenes_from_vqa()
        if transcription_enabled:
            self.fetch_transcription()
        return self.visual_objects, self.visual_scenes, self.visual_captions, self.visual_texts, self.transcript, self.celebrities, self.faces


class VideoPreprocessorBedrockVQA(VideoPreprocessor):
    config = Config(read_timeout=1000) # Extends botocore read timeout to 1000 seconds
    bedrock_client = boto3.client(service_name="bedrock-runtime", config=config)
    
    def __init__(self, 
        label_detection_job_id: str,
        transcription_job_name: str,
        bucket_name: str,
        video_s3_path: str,
        video_transcript_s3_path: str,
        frame_interval: str,
        vqa_model_name: str
        ):

        super().__init__(label_detection_job_id=label_detection_job_id,
            transcription_job_name=transcription_job_name, 
            bucket_name=bucket_name,
            video_s3_path=video_s3_path,
            video_transcript_s3_path=video_transcript_s3_path,
            frame_interval=frame_interval
        )

        self.vqa_model_name = vqa_model_name
        # Current Claude models choose their own sampling; they reject temperature, top_p and top_k.
        self.inferenceConfig = {
            "maxTokens": 2500
        }
    
    def call_vqa(self, image_data: bytes) -> str:
        messages = copy.deepcopy(self.visual_extraction_prompt_template['chat']['messages'])
        messages[0]['content'].insert(0, 
            {
                'image': {
                    'format': 'jpeg',
                    'source': {
                        'bytes': image_data
                    }
                }
            }
        )
        
        call_done = False
        while(not call_done):
            try:
                bedrock_response = self.bedrock_client.converse(
                    modelId=self.vqa_model_name,
                    system=self.visual_extraction_prompt_template['chat'].get('system', []),
                    messages=messages,
                    inferenceConfig=self.inferenceConfig
                )
                call_done = True
            except self.bedrock_client.exceptions.ThrottlingException as e:
                logging.warning("Amazon Bedrock throttling exception")
                time.sleep(60)
            except Exception as e:
                logging.error(f"Error calling VQA: {str(e)}")
                raise e

        del messages
        # Current Claude models can return a reasoning block before the answer, so join the text blocks.
        response: str = "".join(c["text"] for c in bedrock_response['output']['message']['content'] if "text" in c)
        return response
