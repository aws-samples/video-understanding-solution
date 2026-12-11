# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for lib/main_analyzer/index.py (the Fargate video analyzer)."""
import io
import json
import shutil
import time
from unittest import mock

import boto3
import cv2
import numpy as np
from PIL import Image
import pytest
from botocore.exceptions import ClientError

from tests.conftest import FAKE_DB_PASSWORD, FAKE_DB_USER, set_everywhere, ClientFactory, load_module

ENV = {
    "MODEL_ID": "balanced-model",
    "VQA_MODEL_ID": "vqa-model",
    "FRAME_INTERVAL": "1000",
    "EMBEDDING_MODEL_ID": "embed-model",
    "EMBEDDING_DIMENSION": "4",
    "BUCKET_NAME": "vus-bucket",
    "RAW_FOLDER": "source",
    "VIDEO_SCRIPT_FOLDER": "video_timeline",
    "TRANSCRIPTION_FOLDER": "audio_transcript/source",
    "ENTITY_SENTIMENT_FOLDER": "entities",
    "SUMMARY_FOLDER": "summary",
    "VIDEO_CAPTION_FOLDER": "captions",
    "DATABASE_NAME": "videos",
    "VIDEO_TABLE_NAME": "videos",
    "ENTITIES_TABLE_NAME": "entities",
    "CONTENT_TABLE_NAME": "content",
    "SECRET_NAME": "db-secret",
    "DB_WRITER_ENDPOINT": "writer.example.internal",
    "VIDEO_S3_PATH": "source/folder/clip.mp4",
    "TRANSCRIPTION_JOB_NAME": "transcribe-job",
    "LABEL_DETECTION_JOB_ID": "label-job",
    "label_detection_enabled": "1",
    "transcription_enabled": "1",
    "CONFIG_PARAMETER_NAME": "vus-config",
}


@pytest.fixture(scope="module")
def mod():
    return load_module("main_analyzer/index.py", ENV)


@pytest.fixture
def clients(mod, monkeypatch):
    """Fresh mocks for every boto3 client the analyzer uses, plus a mocked DB session."""
    factory = ClientFactory()
    monkeypatch.setattr(boto3, "client", factory)
    for cls in (mod.VideoPreprocessor,):
        monkeypatch.setattr(cls, "s3_client", factory("s3"))
        monkeypatch.setattr(cls, "transcribe_client", factory("transcribe"))
        monkeypatch.setattr(cls, "rekognition_client", factory("rekognition"))
        monkeypatch.setattr(cls, "bedrock_agent_client", factory("bedrock-agent"))
    vqa_client = mock.MagicMock(name="vqa-bedrock")
    vqa_client.exceptions.ThrottlingException = factory("bedrock-runtime").exceptions.ThrottlingException
    monkeypatch.setattr(mod.VideoPreprocessorBedrockVQA, "bedrock_client", vqa_client)
    set_everywhere(monkeypatch, mod, "ssm", factory("ssm"))
    set_everywhere(monkeypatch, mod, "session", mock.MagicMock(name="session"))
    monkeypatch.setattr(time, "sleep", mock.Mock())
    factory.vqa = vqa_client
    return factory


@pytest.fixture
def tiny_video(tmp_path):
    """A 3-second, 10 fps, 64x48 MP4 whose frames change colour every second."""
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(30):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        frame[:, :] = (i * 8 % 256, 100, 200)
        writer.write(frame)
    writer.release()
    return path


def make_pre(mod, **overrides):
    kwargs = dict(
        label_detection_job_id="label-job",
        transcription_job_name="transcribe-job",
        bucket_name="vus-bucket",
        video_s3_path="source/folder/clip.mp4",
        video_transcript_s3_path="audio_transcript/source/folder/clip.mp4.txt",
        frame_interval="1000",
        vqa_model_name="vqa-model",
    )
    kwargs.update(overrides)
    return mod.VideoPreprocessorBedrockVQA(**kwargs)


def make_analyzer(mod, **overrides):
    kwargs = dict(
        model_name="balanced-model",
        embedding_model_name="embed-model",
        bucket_name="vus-bucket",
        video_name="clip.mp4",
        video_path="folder/clip.mp4",
        visual_objects={},
        visual_scenes={},
        visual_captions={},
        visual_texts={},
        transcript={},
        celebrities={},
        faces={},
        summary_folder="summary",
        entity_sentiment_folder="entities",
        video_script_folder="video_timeline",
        transcription_job_name="transcribe-job",
    )
    kwargs.update(overrides)
    return mod.VideoAnalyzerBedrock(**kwargs)


def bedrock_body(payload):
    """An InvokeModel response. Content blocks without a type are text blocks, as the API returns them."""
    if "content" in payload:
        payload = {**payload, "content": [{"type": "text", **c} if "type" not in c else c for c in payload["content"]]}
    return {"body": io.BytesIO(json.dumps(payload).encode())}


def face_dict(confidence=99, low=20, high=30, top=0.1, left=0.2, height=0.3, width=0.4, conf=99, **values):
    attrs = {}
    for key in ("Beard", "Eyeglasses", "EyesOpen", "Sunglasses", "MouthOpen", "Mustache"):
        attrs[key] = {"Value": values.get(key, False), "Confidence": conf}
    attrs["Gender"] = {"Value": values.get("Gender", "Female"), "Confidence": conf}
    return {
        "Confidence": confidence,
        "AgeRange": {"Low": low, "High": high},
        "BoundingBox": {"Top": top, "Left": left, "Height": height, "Width": width},
        **attrs,
    }


def celeb_dict(name="Jane Star", match=99, top=0.1, left=0.2, height=0.3, width=0.4):
    return {
        "Name": name,
        "MatchConfidence": match,
        "Face": {"BoundingBox": {"Top": top, "Left": left, "Height": height, "Width": width}},
    }


class SyncPool:
    """Drop-in for multiprocessing.Pool that maps in-process so coverage and mocks apply."""

    def __init__(self, *_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def map(self, fn, items):
        return [fn(i) for i in items]


# ------------------------------------------------------------------ module setup


def test_module_reads_secret_and_flags(mod):
    assert mod.engine.url.drivername == "postgresql+psycopg2"
    assert mod.label_detection_enabled is True and mod.transcription_enabled is True


def test_db_login_is_read_when_the_analyzer_connects_not_at_start_up(mod):
    """The first connection comes at the end of a long analysis, possibly after the 30-day rotation."""
    settings = mod._siblings["settings"]
    secrets = mod._factory.clients["secretsmanager"]
    assert mod.engine.url.password is None and mod.engine.url.username is None
    secrets.get_secret_value.return_value = {"SecretString": json.dumps({"username": FAKE_DB_USER, "password": "p#w?d"})}
    cparams = {}
    settings.use_current_credentials(None, None, [], cparams)
    assert cparams == {"user": FAKE_DB_USER, "password": "p#w?d"}
    assert mod.label_detection_enabled is True and mod.transcription_enabled is True


def test_module_flags_off_when_not_one():
    other = load_module("main_analyzer/index.py", {**ENV, "label_detection_enabled": "0", "transcription_enabled": "0"})
    assert other.label_detection_enabled is False and other.transcription_enabled is False


# ---------------------------------------------------------------- finding classes


def test_celebrity_finding_display_and_face_matching(mod):
    celeb = mod.CelebrityFinding(celeb_dict(top=0.123, left=0.456))
    assert celeb.name == "Jane Star" and celeb.match_confidence == 99
    assert celeb.display().startswith("Name is Jane Star. ")
    assert "0.46 of frame's width from left and 0.12 of frame's height from top" in celeb.display()
    assert celeb.is_matching_face(0.15, 0.5, 0.3, 0.4) is True
    assert celeb.is_matching_face(0.5, 0.456, 0.3, 0.4) is False


def test_face_finding_display_includes_only_confident_features(mod):
    face = mod.FaceFinding(face_dict(Beard=True, Mustache=True, Sunglasses=True, Eyeglasses=True, MouthOpen=True, EyesOpen=True, Gender="Male"))
    text = face.display()
    for expected in (
        "about 20 to 30 years old",
        "Identifed gender is male",
        "Person has beard",
        "Person has mustache",
        "Person wears sunglasses",
        "Person wears eyeglasses",
        "mouth is open",
        "eyes are open",
        "0.2 of frame's width from left",
    ):
        assert expected in text

    negative = mod.FaceFinding(face_dict()).display()
    for expected in ("no beard", "no mustache", "No sunglasses", "does not wear eyeglasses", "not opened", "eyes are closed"):
        assert expected in negative

    unsure = mod.FaceFinding(face_dict(conf=50)).display()
    assert "beard" not in unsure and "gender" not in unsure


def test_face_duplicate_detection_by_age_range(mod):
    face = mod.FaceFinding(face_dict(low=20, high=30))
    assert face.is_duplicate([mod.FaceFinding(face_dict(low=22, high=33))]) is True
    assert face.is_duplicate([mod.FaceFinding(face_dict(low=40, high=50))]) is False
    assert face.is_duplicate([]) is False


def test_object_finding_display(mod):
    assert mod.ObjectFinding("Car", 91.0).display() == "Car"


# ---------------------------------------------------------- preprocessor: config


def test_retrieve_config_and_prompts(mod, clients):
    clients("ssm").get_parameter.return_value = {
        "Parameter": {"Value": json.dumps({"visual_extraction_prompt": {"prompt_id": "P", "variant_name": "claude3", "version_id": "2"}})}
    }
    clients("bedrock-agent").get_prompt.return_value = {
        "variants": [
            {"name": "other", "templateConfiguration": {"chat": "wrong"}},
            {"name": "claude3", "templateConfiguration": {"chat": {"messages": []}}},
        ]
    }
    pre = make_pre(mod)
    pre.retrieve_config()
    pre.retrieve_prompts()

    clients("ssm").get_parameter.assert_called_once_with(Name="vus-config")
    clients("bedrock-agent").get_prompt.assert_called_once_with(promptIdentifier="P", promptVersion="2")
    assert pre.visual_extraction_prompt_template == {"chat": {"messages": []}}


def test_retrieve_config_without_prompt_config_fails(mod, clients):
    clients("ssm").get_parameter.return_value = {"Parameter": {"Value": json.dumps({"label_detection_enabled": "1"})}}
    with pytest.raises(Exception, match="Prompt configuration not found"):
        make_pre(mod).retrieve_config()


# ------------------------------------------------------- preprocessor: waiting


def test_wait_for_label_detection_polls_until_done(mod, clients):
    rek = clients("rekognition")
    rek.get_label_detection.side_effect = [{"JobStatus": "IN_PROGRESS"}, {"JobStatus": "IN_PROGRESS"}, {"JobStatus": "SUCCEEDED"}]
    make_pre(mod).wait_for_rekognition_label_detection(sort_by="TIMESTAMP")
    assert rek.get_label_detection.call_count == 3
    assert time.sleep.call_count == 2


def test_wait_for_transcription_refreshes_status_until_done(mod, clients):
    tr = clients("transcribe")
    tr.get_transcription_job.side_effect = [
        {"TranscriptionJob": {"TranscriptionJobStatus": status}} for status in ("QUEUED", "IN_PROGRESS", "COMPLETED")
    ]
    make_pre(mod).wait_for_transcription_job()
    assert tr.get_transcription_job.call_count == 3


@pytest.mark.parametrize("labels,transcribe", [(True, True), (False, False), (True, False)])
def test_wait_for_dependencies_respects_flags(mod, clients, monkeypatch, labels, transcribe):
    set_everywhere(monkeypatch, mod, "label_detection_enabled", labels)
    set_everywhere(monkeypatch, mod, "transcription_enabled", transcribe)
    pre = make_pre(mod)
    pre.wait_for_rekognition_label_detection = mock.Mock()
    pre.wait_for_transcription_job = mock.Mock()
    pre.wait_for_dependencies()
    assert pre.wait_for_rekognition_label_detection.called is labels
    assert pre.wait_for_transcription_job.called is transcribe


# ------------------------------------------------- preprocessor: label results


def label(ts, name, confidence):
    return {"Timestamp": ts, "Label": {"Name": name, "Confidence": confidence}}


def test_extract_visual_objects_registers_people_text_and_unique_labels(mod, clients):
    pre = make_pre(mod)
    pre.extract_visual_objects(
        {
            "Labels": [
                label(0, "Person", 99.0),
                label(0, "Person", 99.5),
                label(0, "Car", 85.0),
                label(500, "Person", 60.0),
                label(1500, "Text", 90.0),
            ]
        }
    )
    assert [o.label for o in pre.visual_objects[0]] == ["Person", "Car"]
    assert pre.person_timestamps_millis == [0, 0]
    assert pre.text_timestamps_millis == [1500]
    assert set(pre.visual_objects) == {0, 500, 1500}


def test_iterate_object_detection_paginates(mod, clients):
    rek = clients("rekognition")
    rek.get_label_detection.side_effect = [
        {"JobStatus": "SUCCEEDED", "VideoMetadata": {"DurationMillis": 4200}, "Labels": [label(0, "Dog", 95.0)], "NextToken": "t1"},
        {"JobStatus": "SUCCEEDED", "Labels": [label(1000, "Cat", 95.0)]},
    ]
    pre = make_pre(mod)
    pre.iterate_object_detection_result()

    assert pre.video_duration_millis == 4200 and pre.video_duration_seconds == 4.2
    assert set(pre.visual_objects) == {0, 1000}
    assert rek.get_label_detection.call_args.kwargs["NextToken"] == "t1"
    # Every page uses the same order; the default (NAME) would reorder the later pages.
    assert [c.kwargs["SortBy"] for c in rek.get_label_detection.call_args_list] == ["TIMESTAMP", "TIMESTAMP"]


def test_iterate_object_detection_skips_failed_job(mod, clients):
    clients("rekognition").get_label_detection.return_value = {"JobStatus": "FAILED"}
    pre = make_pre(mod)
    pre.iterate_object_detection_result()
    assert pre.visual_objects == {}


def test_fetch_transcription_reads_s3_json(mod, clients):
    clients("transcribe").get_transcription_job.return_value = {"TranscriptionJob": {"TranscriptionJobStatus": "COMPLETED"}}
    clients("s3").get_object.return_value = {"Body": io.BytesIO(b'{"results": {"items": []}}')}
    pre = make_pre(mod)
    pre.fetch_transcription()
    clients("s3").get_object.assert_called_once_with(Bucket="vus-bucket", Key="audio_transcript/source/folder/clip.mp4.txt")
    assert pre.transcript == {"results": {"items": []}}


def test_fetch_transcription_skips_failed_job(mod, clients):
    clients("transcribe").get_transcription_job.return_value = {"TranscriptionJob": {"TranscriptionJobStatus": "FAILED"}}
    pre = make_pre(mod)
    pre.fetch_transcription()
    clients("s3").get_object.assert_not_called()
    assert pre.transcript == {}


# ------------------------------------------------------- preprocessor: frames


def test_download_video_and_load_metadata(mod, clients, tiny_video, tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    clients("s3").download_file.side_effect = lambda bucket, key, filename: shutil.copy(tiny_video, filename)
    pre = make_pre(mod)
    pre.download_video_and_load_metadata()

    clients("s3").download_file.assert_called_once_with("vus-bucket", "source/folder/clip.mp4", "clip.mp4")
    assert pre.video_filename == "clip.mp4"
    assert pre.video_duration_millis == 3000


def test_extract_frame_returns_resized_jpeg(mod, clients, tiny_video):
    pre = make_pre(mod)
    pre.video_filename = str(tiny_video)
    ts, image = pre._extract_frame(1000)
    assert ts == 1000 and image[:2] == b"\xff\xd8"
    decoded = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (512, 512)


def test_extract_frame_converts_opencv_bgr_to_rgb(mod, clients):
    blue_bgr = np.zeros((48, 64, 3), dtype=np.uint8)
    blue_bgr[:, :] = (255, 0, 0)
    capture = mock.MagicMock()
    capture.read.return_value = (True, blue_bgr)
    pre = make_pre(mod)
    pre.load_video = mock.Mock(return_value=capture)
    _, image = pre._extract_frame(0)
    r, g, b = Image.open(io.BytesIO(image)).convert("RGB").getpixel((10, 10))
    assert b > 200 and r < 50 and g < 50


def test_extract_frame_past_end_returns_none(mod, clients, tiny_video):
    pre = make_pre(mod)
    pre.video_filename = str(tiny_video)
    assert pre._extract_frame(60000) is None


def test_extract_frame_skips_frame_that_cannot_be_resized(mod, clients, tiny_video, monkeypatch):
    pre = make_pre(mod)
    pre.video_filename = str(tiny_video)
    monkeypatch.setattr(cv2, "resize", mock.Mock(side_effect=cv2.error("empty")))
    assert pre._extract_frame(0) is None


def test_extract_frame_releases_capture(mod, clients):
    capture = mock.MagicMock()
    capture.read.return_value = (False, None)
    pre = make_pre(mod)
    pre.load_video = mock.Mock(return_value=capture)
    assert pre._extract_frame(0) is None
    capture.release.assert_called_once()


def test_extract_frames_merges_regular_text_and_person_timestamps(mod, clients, monkeypatch):
    set_everywhere(monkeypatch, mod, "Pool", SyncPool)
    pre = make_pre(mod)
    pre.video_duration_millis = 3000
    pre.text_timestamps_millis = [1100, 1500]  # 1100 is within 250 ms of 1000, so it is dropped
    pre.person_timestamps_millis = [1900, 2600]  # 1900 joins frame 2000; 2600 needs its own frame
    pre._extract_frame = lambda ts: None if ts == 0 else [ts, f"img{ts}".encode()]

    pre.extract_frames()

    assert [f[0] for f in pre.frame_bytes] == [1000, 2000, 1500]
    assert sorted(f[0] for f in pre.person_frame_bytes) == [2000, 2600]


def test_detect_faces_and_celebrities_dedupes_against_celebrities(mod, clients):
    rek = clients("rekognition")
    rek.recognize_celebrities.return_value = {
        "CelebrityFaces": [celeb_dict(), celeb_dict(name="Low Match", match=50)],
        "UnrecognizedFaces": [{}],
    }
    rek.detect_faces.return_value = {
        "FaceDetails": [
            face_dict(),  # same box as the celebrity, skipped
            face_dict(top=0.7, left=0.7, low=40, high=50),
            face_dict(top=0.8, left=0.8, low=41, high=51),  # duplicate age range, skipped
            face_dict(confidence=50, top=0.6, left=0.6),  # low confidence, skipped
        ]
    }
    pre = make_pre(mod)
    pre._detect_faces_and_celebrities_at_timestamp([2000, b"jpeg"])

    assert [c.name for c in pre.celebrities[2000]] == ["Jane Star"]
    assert [(f.age_low, f.top) for f in pre.faces[2000]] == [(40, 0.7)]
    rek.detect_faces.assert_called_once_with(Image={"Bytes": b"jpeg"}, Attributes=["ALL"])


def test_no_entry_when_every_celebrity_and_face_is_below_the_threshold(mod, clients):
    """An empty entry would put a bare "Celebrities:" or "Faces:" line in the timeline."""
    rek = clients("rekognition")
    rek.recognize_celebrities.return_value = {"CelebrityFaces": [celeb_dict(match=80)], "UnrecognizedFaces": [{}]}
    rek.detect_faces.return_value = {"FaceDetails": [face_dict(confidence=50)]}
    pre = make_pre(mod)
    pre._detect_faces_and_celebrities_at_timestamp([6500, b"x"])
    assert pre.celebrities == {} and pre.faces == {}


def test_detect_faces_skipped_when_every_face_is_a_celebrity(mod, clients):
    rek = clients("rekognition")
    rek.recognize_celebrities.return_value = {"CelebrityFaces": [celeb_dict()], "UnrecognizedFaces": []}
    pre = make_pre(mod)
    pre._detect_faces_and_celebrities_at_timestamp([0, b"x"])
    rek.detect_faces.assert_not_called()
    assert 0 not in pre.faces


def test_detect_faces_with_no_face_details(mod, clients):
    rek = clients("rekognition")
    rek.recognize_celebrities.return_value = {"CelebrityFaces": [], "UnrecognizedFaces": [{}]}
    rek.detect_faces.return_value = {"FaceDetails": []}
    pre = make_pre(mod)
    pre._detect_faces_and_celebrities_at_timestamp([0, b"x"])
    assert pre.faces == {} and pre.celebrities == {}


def test_detect_faces_and_celebrities_runs_every_person_frame(mod, clients, caplog):
    pre = make_pre(mod)
    pre.person_frame_bytes = [[0, b"a"], [1000, b"b"]]
    seen = []
    pre._detect_faces_and_celebrities_at_timestamp = lambda item: seen.append(item[0])
    with caplog.at_level("WARNING"):
        pre.detect_faces_and_celebrities()
    assert sorted(seen) == [0, 1000]
    assert "before objects detection" in caplog.text


# ------------------------------------------------------------ preprocessor: VQA

VQA_OK = 'Here: {"scene": "A kitchen", "caption": "Chef cooking", "text": ["MENU", "Open 24h"]}'


def test_extract_scene_from_vqa_parses_scene_caption_and_text(mod, clients):
    pre = make_pre(mod)
    pre.call_vqa = mock.Mock(return_value=VQA_OK)
    pre._extract_scene_from_vqa([3000, b"img"])
    assert pre.visual_scenes == {3000: "A kitchen"}
    assert pre.visual_captions == {3000: "Chef cooking"}
    assert pre.visual_texts == {3000: ["MENU", "Open 24h"]}


def test_extract_scene_from_vqa_without_text(mod, clients):
    pre = make_pre(mod)
    pre.call_vqa = mock.Mock(return_value='{"scene": "Sky", "caption": "Clouds", "text": []}')
    pre._extract_scene_from_vqa([0, b"img"])
    assert pre.visual_scenes == {0: "Sky"} and pre.visual_texts == {}


def test_extract_scene_from_vqa_skips_unparseable_answer(mod, clients):
    pre = make_pre(mod)
    pre.call_vqa = mock.Mock(return_value="I cannot help with that.")
    pre._extract_scene_from_vqa([0, b"img"])
    assert pre.visual_scenes == {}


def test_extract_scene_from_vqa_logs_and_reraises(mod, clients, caplog):
    pre = make_pre(mod)
    pre.call_vqa = mock.Mock(side_effect=RuntimeError("model down"))
    with pytest.raises(RuntimeError), caplog.at_level("ERROR"):
        pre._extract_scene_from_vqa([7000, b"img"])
    assert "frame at timestamp: 7000" in caplog.text


def test_extract_scenes_from_vqa_skips_a_failed_frame_and_keeps_the_rest(mod, clients, caplog):
    pre = make_pre(mod)
    pre.frame_bytes = [[0, b"a"], [1000, b"b"]]
    def call_vqa(**kwargs):
        if b"a" in kwargs.values():
            raise RuntimeError("ModelErrorException")
        return VQA_OK
    pre.call_vqa = call_vqa
    with caplog.at_level("ERROR"):
        pre.extract_scenes_from_vqa()
    assert set(pre.visual_scenes) == {1000}
    assert "Skipping a frame after an error" in caplog.text and "ModelErrorException" in caplog.text


def access_denied():
    return ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no model access"}}, "InvokeModel")


def test_extract_scenes_from_vqa_stops_when_every_frame_fails(mod, clients):
    """A failure on every frame points at the setup (no model access, a missing permission), not the video."""
    pre = make_pre(mod)
    pre.frame_bytes = [[0, b"a"], [1000, b"b"]]
    pre.call_vqa = mock.Mock(side_effect=access_denied())
    with pytest.raises(RuntimeError, match="Scene extraction failed for all 2 frames"):
        pre.extract_scenes_from_vqa()


def test_face_detection_failing_on_every_frame_is_logged_and_the_analysis_goes_on(mod, clients, caplog):
    """Face and celebrity detection is optional, so losing it must not cost the scenes and transcript."""
    pre = make_pre(mod)
    pre.person_frame_bytes = [[0, b"a"], [1000, b"b"], [2000, b"c"]]
    pre._detect_faces_and_celebrities_at_timestamp = mock.Mock(side_effect=access_denied())
    with caplog.at_level("ERROR"):
        pre.detect_faces_and_celebrities()
    assert "Face and celebrity detection failed for all 3 frames" in caplog.text
    assert "Continuing without it" in caplog.text
    assert pre.faces == {}


def test_one_or_two_frames_that_fail_on_their_own_are_only_skipped(mod, clients):
    """A short clip with one person frame must not fail the whole analysis on one bad image."""
    pre = make_pre(mod)
    pre.person_frame_bytes = [[0, b"a"], [1000, b"b"]]
    bad_image = ClientError({"Error": {"Code": "InvalidImageFormatException", "Message": "bad"}}, "DetectFaces")
    pre._detect_faces_and_celebrities_at_timestamp = mock.Mock(side_effect=bad_image)
    pre.detect_faces_and_celebrities()
    assert pre._detect_faces_and_celebrities_at_timestamp.call_count == 2


@pytest.mark.parametrize("response", [None, "not a dict", {"Error": None}, {}])
def test_an_error_without_a_usable_response_is_skipped_not_misreported(mod, clients, response):
    """Checking the error code must not raise on its own and hide the frame's real error."""
    pre = make_pre(mod)
    pre.person_frame_bytes = [[0, b"a"]]
    error = RuntimeError("odd failure")
    error.response = response
    pre._detect_faces_and_celebrities_at_timestamp = mock.Mock(side_effect=error)
    pre.detect_faces_and_celebrities()
    assert pre._detect_faces_and_celebrities_at_timestamp.call_count == 1


def test_three_or_more_frames_all_failing_stop_the_analysis_whatever_the_error(mod, clients):
    pre = make_pre(mod)
    pre.frame_bytes = [[0, b"a"], [1000, b"b"], [2000, b"c"]]
    pre.call_vqa = mock.Mock(side_effect=RuntimeError("ValidationException: unknown model"))
    with pytest.raises(RuntimeError, match="Scene extraction failed for all 3 frames"):
        pre.extract_scenes_from_vqa()


def test_frames_are_not_checked_when_there_are_none(mod, clients):
    pre = make_pre(mod)
    pre.frame_bytes = []
    pre.extract_scenes_from_vqa()
    assert pre.visual_scenes == {}


def test_detect_faces_and_celebrities_skips_a_failed_frame_and_keeps_the_rest(mod, clients, caplog):
    pre = make_pre(mod)
    pre.person_frame_bytes = [[0, b"a"], [1000, b"b"]]
    done = []
    def worker(frame):
        if frame[0] == 0:
            raise RuntimeError("ProvisionedThroughputExceededException")
        done.append(frame[0])
    pre._detect_faces_and_celebrities_at_timestamp = worker
    with caplog.at_level("ERROR"):
        pre.detect_faces_and_celebrities()
    assert done == [1000]
    assert "ProvisionedThroughputExceededException" in caplog.text


def test_rekognition_client_backs_off_when_throttled():
    made = []
    inner = ClientFactory()
    def factory(*args, **kwargs):
        made.append((args[0] if args else kwargs.get("service_name"), kwargs))
        return inner(*args, **kwargs)
    load_module("main_analyzer/index.py", ENV, factory=factory)
    [config] = [kw["config"] for name, kw in made if name == "rekognition"]
    assert config.retries == {"max_attempts": 10, "mode": "adaptive"}


def test_extract_scenes_from_vqa_covers_every_frame(mod, clients):
    pre = make_pre(mod)
    pre.frame_bytes = [[0, b"a"], [1000, b"b"]]
    pre.call_vqa = mock.Mock(return_value=VQA_OK)
    pre.extract_scenes_from_vqa()
    assert set(pre.visual_scenes) == {0, 1000}


def test_call_vqa_puts_image_first_and_does_not_mutate_template(mod, clients):
    clients.vqa.converse.return_value = {"output": {"message": {"content": [{"text": "answer"}]}}}
    pre = make_pre(mod)
    pre.visual_extraction_prompt_template = {"chat": {"messages": [{"role": "user", "content": [{"text": "task"}]}]}}

    assert pre.call_vqa(b"jpegbytes") == "answer"
    kwargs = clients.vqa.converse.call_args.kwargs
    assert kwargs["modelId"] == "vqa-model"
    assert kwargs["messages"][0]["content"][0] == {"image": {"format": "jpeg", "source": {"bytes": b"jpegbytes"}}}
    assert kwargs["inferenceConfig"] == {"maxTokens": 2500}
    assert "additionalModelRequestFields" not in kwargs  # current Claude models reject top_k
    assert pre.visual_extraction_prompt_template["chat"]["messages"][0]["content"] == [{"text": "task"}]
    assert kwargs["system"] == []


def test_call_vqa_skips_the_reasoning_block_of_current_models(mod, clients):
    clients.vqa.converse.return_value = {"output": {"message": {"content": [
        {"reasoningContent": {"reasoningText": {"text": "", "signature": "sig"}}},
        {"text": '{"scene": "Snowy peaks", "caption": "Fog", "text": []}'},
    ]}}}
    pre = make_pre(mod)
    pre.visual_extraction_prompt_template = {"chat": {"messages": [{"role": "user", "content": []}]}}
    assert pre.call_vqa(b"x") == '{"scene": "Snowy peaks", "caption": "Fog", "text": []}'


def test_call_vqa_sends_the_managed_system_prompt(mod, clients):
    clients.vqa.converse.return_value = {"output": {"message": {"content": [{"text": "answer"}]}}}
    pre = make_pre(mod)
    system = [{"text": "Answer in JSON with scene, caption and text."}]
    pre.visual_extraction_prompt_template = {"chat": {"system": system, "messages": [{"role": "user", "content": []}]}}
    pre.call_vqa(b"x")
    assert clients.vqa.converse.call_args.kwargs["system"] == system


def test_call_vqa_retries_on_throttling_and_raises_other_errors(mod, clients):
    pre = make_pre(mod)
    pre.visual_extraction_prompt_template = {"chat": {"messages": [{"role": "user", "content": []}]}}
    throttle = clients.vqa.exceptions.ThrottlingException()
    clients.vqa.converse.side_effect = [throttle, {"output": {"message": {"content": [{"text": "ok"}]}}}]
    assert pre.call_vqa(b"x") == "ok"
    time.sleep.assert_called_with(60)

    clients.vqa.converse.side_effect = ValueError("bad image")
    with pytest.raises(ValueError):
        pre.call_vqa(b"x")


@pytest.mark.parametrize("labels,transcribe", [(True, True), (False, False)])
def test_preprocessor_run_orchestrates_steps(mod, clients, monkeypatch, labels, transcribe):
    set_everywhere(monkeypatch, mod, "label_detection_enabled", labels)
    set_everywhere(monkeypatch, mod, "transcription_enabled", transcribe)
    pre = make_pre(mod)
    steps = [
        "retrieve_config",
        "retrieve_prompts",
        "download_video_and_load_metadata",
        "iterate_object_detection_result",
        "extract_frames",
        "detect_faces_and_celebrities",
        "extract_scenes_from_vqa",
        "fetch_transcription",
    ]
    for step in steps:
        setattr(pre, step, mock.Mock(name=step))

    result = pre.run()

    assert len(result) == 7
    assert pre.iterate_object_detection_result.called is labels
    assert pre.detect_faces_and_celebrities.called is labels
    assert pre.fetch_transcription.called is transcribe
    assert pre.extract_frames.called and pre.extract_scenes_from_vqa.called


# --------------------------------------------------------- analyzer: preprocess


def test_preprocess_visual_objects_keeps_confident_top_labels(mod, clients):
    objs = {
        2000: [mod.ObjectFinding(f"L{i}", 81.0 + i) for i in range(12)],
        1000: [mod.ObjectFinding("Faint", 10.0)],
    }
    an = make_analyzer(mod, visual_objects=objs)
    an.preprocess_visual_objects()

    assert [ts for ts, _ in an.visual_objects] == [2000]
    labels = an.visual_objects[0][1]
    assert labels == [f"L{i}" for i in range(11, 1, -1)]
    assert len(objs[2000]) == 12  # original input untouched


def test_preprocess_visual_objects_drops_labels_that_repeat_the_previous_timestamp(mod, clients):
    objs = {
        0: [mod.ObjectFinding("Dragon", 95.0)],
        500: [mod.ObjectFinding("Dragon", 96.0)],  # same labels as 0
        1000: [mod.ObjectFinding("Faint", 10.0)],  # nothing confident
        1500: [mod.ObjectFinding("Dragon", 95.0)],  # same as the last kept one
        2000: [mod.ObjectFinding("Girl", 95.0), mod.ObjectFinding("Dragon", 90.0)],
        2500: [mod.ObjectFinding("Dragon", 95.0)],  # changed again
    }
    an = make_analyzer(mod, visual_objects=objs)
    an.preprocess_visual_objects()
    assert an.visual_objects == [(0, ["Dragon"]), (2000, ["Girl", "Dragon"]), (2500, ["Dragon"])]


def test_preprocess_visual_texts_drops_empty_and_repeated_text(mod, clients):
    an = make_analyzer(
        mod,
        visual_texts={
            3000: ["SALE", "50%"],
            0: ["SALE", "50%"],
            1000: ["SALE", "50%"],
            2000: [],
            4000: ["NEW"],
        },
    )
    an.preprocess_visual_texts()
    assert an.visual_texts == [(0, ["SALE", "50%"]), (4000, ["NEW"])]


def test_preprocess_transcript_formats_speakers_languages_and_punctuation(mod, clients):
    transcript = {
        "results": {
            "items": [
                {"type": "pronunciation", "start_time": "0.5", "speaker_label": "spk_0", "language_code": "en-US", "alternatives": [{"content": "Hello"}]},
                {"type": "punctuation", "alternatives": [{"content": ","}]},
                {"type": "pronunciation", "start_time": "1.25", "alternatives": [{"content": "world"}]},
            ]
        }
    }
    an = make_analyzer(mod, transcript=transcript)
    an.preprocess_transcript()
    assert an.transcript == [(500, " Speaker 1 in en-US: Hello"), (501, ","), (1250, ": world")]


def test_preprocess_transcript_empty_and_malformed(mod, clients):
    an = make_analyzer(mod, transcript={})
    an.preprocess_transcript()
    assert an.transcript == []

    bad = make_analyzer(mod, transcript={"results": {"items": [{"type": "pronunciation", "alternatives": [{"content": "x"}]}]}})
    with pytest.raises(KeyError):
        bad.preprocess_transcript()


def test_generate_combined_video_script_and_captions_are_timeline_sorted(mod, clients):
    celeb = mod.CelebrityFinding(celeb_dict())
    face = mod.FaceFinding(face_dict())
    an = make_analyzer(mod)
    an.visual_objects = [(2000, ["Car", "Road"])]
    an.visual_scenes = [(1000, "Street")]
    an.visual_texts = [(1500, ["STOP"])]
    an.transcript = [(500, " Speaker 1 : hi")]
    an.celebrities = [(3000, [celeb])]
    an.faces = [(3000, [face])]
    an.visual_captions = [(1000, "A car on a street")]

    an.generate_combined_video_script()
    an.generate_visual_captions()

    lines = an.combined_video_script.split("\n")
    assert lines[0] == "0.5:Voice: Speaker 1 : hi"
    assert lines[1] == "1.0:Scene:Street"
    assert lines[2] == "1.5:Texts:STOP"
    assert lines[3] == "2.0:Objects:Car,Road"
    assert lines[4].startswith("3.0:Celebrities:Celeb 1:Name is Jane Star")
    assert lines[5].startswith("3.0:Faces:Face 1:The person is about 20 to 30")
    assert an.all_combined_video_script == an.combined_video_script
    assert an.combined_visual_captions == "0.5:Voice: Speaker 1 : hi\n1.0:Caption:A car on a street"


def test_simple_preprocessors_sort_by_timestamp(mod, clients):
    an = make_analyzer(mod, visual_scenes={2: "b", 1: "a"}, visual_captions={2: "y", 1: "x"}, celebrities={2: [], 1: []}, faces={3: [], 1: []})
    an.preprocess_visual_scenes()
    an.preprocess_visual_captions()
    an.preprocess_celebrities()
    an.preprocess_faces()
    assert an.visual_scenes == [(1, "a"), (2, "b")]
    assert an.visual_captions == [(1, "x"), (2, "y")]
    assert [t for t, _ in an.celebrities] == [1, 2]
    assert [t for t, _ in an.faces] == [1, 3]


# ------------------------------------------------------------- analyzer: language


def transcription_job(status="COMPLETED", codes=None):
    job = {"TranscriptionJobStatus": status}
    if codes is not None:
        job["LanguageCodes"] = codes
    return {"TranscriptionJob": job}


@pytest.mark.parametrize(
    "job,expected",
    [
        (transcription_job(codes=[{"LanguageCode": "id-ID", "DurationInSeconds": 30.0}]), "id"),
        (transcription_job(codes=[{"LanguageCode": "fr", "DurationInSeconds": 5.0}]), "fr"),
        (transcription_job(codes=[{"LanguageCode": "ja-JP", "DurationInSeconds": 1.0}]), "en"),
        (transcription_job(codes=[]), "en"),
        (transcription_job(status="FAILED", codes=[{"LanguageCode": "de-DE", "DurationInSeconds": 9.0}]), "en"),
        (transcription_job(), "en"),
    ],
)
def test_get_language_code(mod, clients, job, expected):
    clients("transcribe").get_transcription_job.return_value = job
    an = make_analyzer(mod)
    assert an.get_language_code() == expected
    assert an.language_code == expected


def test_get_language_code_defaults_without_transcription(mod, clients, monkeypatch):
    set_everywhere(monkeypatch, mod, "transcription_enabled", False)
    an = make_analyzer(mod)
    assert an.get_language_code() == "en"
    clients("transcribe").get_transcription_job.assert_not_called()


def test_prompt_translate_caches_language(mod, clients):
    an = make_analyzer(mod)
    an.language_code = "en"
    assert an.prompt_translate().endswith("MUST be in 'en'")
    an.language_code = "id"
    assert an.prompt_translate().endswith("MUST be in 'id', not 'en'")
    clients("transcribe").get_transcription_job.assert_not_called()

    fresh = make_analyzer(mod)
    clients("transcribe").get_transcription_job.return_value = transcription_job()
    fresh.prompt_translate()
    assert fresh.language_code == "en"


# ---------------------------------------------------- analyzer: summary/entities


def scripted_analyzer(mod, script):
    an = make_analyzer(mod)
    an.language_code = "en"
    an.combined_video_script = script
    an.call_llm = mock.Mock(side_effect=lambda system, prompt, **kw: f"answer#{an.call_llm.call_count}")
    return an


def test_generate_summary_single_chunk(mod, clients):
    an = scripted_analyzer(mod, "0.0:Scene:Kitchen")
    assert an.generate_summary() == "answer#1"
    system, prompt = an.call_llm.call_args.args
    assert "<Video Timeline>\n0.0:Scene:Kitchen\n</Video Timeline>" in prompt
    assert an.call_llm.call_args.kwargs == {"stop_sequences": ["<Task>"]}


def test_generate_summary_rolls_over_multiple_chunks(mod, clients):
    script = "\n".join(f"{i}.0:Scene:frame {i}" for i in range(60))
    an = scripted_analyzer(mod, script)
    an.video_script_chunk_size_for_summary_generation = 300
    an.video_script_chunk_overlap_for_summary_generation = 20

    summary = an.generate_summary()

    calls = an.call_llm.call_args_list
    assert len(calls) > 2
    assert summary == f"answer#{len(calls)}"
    assert "only for the first part" in calls[0].args[1]
    assert "only for part 2 of the video" in calls[1].args[1]
    assert "answer#1" in calls[1].args[1]  # rolling summary is carried forward
    assert "which is the LAST part" in calls[-1].args[1]
    for call in calls[1:]:
        timeline = call.args[1].split("<Video Timeline>\n")[1]
        assert timeline.startswith("\n") or timeline[0].isdigit()


def test_extract_sentiment_single_chunk(mod, clients):
    an = scripted_analyzer(mod, "0.0:Voice:I love this phone")
    an.video_rolling_summary = "A phone review."
    assert an.extract_sentiment() == "answer#1"
    prompt = an.call_llm.call_args.args[1]
    assert "A phone review." in prompt and "entity|sentiment|sentiment's reason" in prompt
    assert an.call_llm.call_args.kwargs == {"stop_sequences": ["<Task>"]}


def test_extract_sentiment_rolls_over_multiple_chunks(mod, clients):
    script = "\n".join(f"{i}.0:Voice:sentence {i}" for i in range(80))
    an = scripted_analyzer(mod, script)
    an.video_script_chunk_size_for_entities_extraction = 300
    an.video_script_chunk_overlap_for_entities_extraction = 20

    result = an.extract_sentiment()

    calls = an.call_llm.call_args_list
    assert len(calls) > 2 and result == f"answer#{len(calls)}"
    assert "INTERMEDIATE" in calls[0].args[1]
    assert "Entities:\nanswer#1" in calls[1].args[1]
    assert "LAST part" in calls[-1].args[1]
    assert all(c.kwargs == {"stop_sequences": ["<Task>"]} for c in calls)


def test_chunking_tolerates_chunk_without_newline(mod, clients):
    an = scripted_analyzer(mod, "x" * 1000)
    an.video_script_chunk_size_for_summary_generation = 300
    an.video_script_chunk_overlap_for_summary_generation = 20
    an.video_script_chunk_size_for_entities_extraction = 300
    an.video_script_chunk_overlap_for_entities_extraction = 20
    an.generate_summary()
    an.extract_sentiment()
    assert an.call_llm.call_count > 4


# ----------------------------------------------------------------- analyzer: run


def test_analyzer_run_builds_summary_entities_and_script(mod, clients):
    an = make_analyzer(mod, visual_scenes={0: "Desk"}, visual_objects={0: [mod.ObjectFinding("Laptop", 95.0)]})
    an.language_code = "en"
    an.call_llm = mock.Mock(side_effect=["The summary", "laptop|neutral|N/A\n"])
    an.run()
    assert an.summary == "The summary"
    assert an.entities == "laptop|neutral|N/A\n"
    assert an.video_script == "0.0:Objects:Laptop\n0.0:Scene:Desk"


# --------------------------------------------------------------- analyzer: store


def test_store_summary_result_writes_s3_and_updates_db(mod, clients):
    an = make_analyzer(mod)
    an.summary = "Summary text"
    an.call_embedding_llm = mock.Mock(return_value=[0.1, 0.2, 0.3, 0.4])
    an.store_summary_result()

    clients("s3").put_object.assert_called_once_with(Body="Summary text", Bucket="vus-bucket", Key="summary/folder/clip.mp4.txt")
    stmt = mod.session.execute.call_args.args[0]
    sql = str(stmt.compile(dialect=mod.engine.dialect))
    assert sql.startswith("UPDATE videos SET summary=") and "WHERE videos.name =" in sql
    mod.session.commit.assert_not_called()  # store() commits every write at once


def test_store_sentiment_result_parses_rows(mod, clients):
    an = make_analyzer(mod)
    an.entities = (
        "Here are the entities:\n"
        "Amazon| positive |Fast delivery praised\n"
        "John Doe|N/A|No sentiment for person\n"
        "weather|mixed|Rain then sun\n"
        "broken line without pipes\n"
        "price|unknown|not a valid sentiment\n"
    )
    an.store_sentiment_result()

    body = clients("s3").put_object.call_args.kwargs["Body"]
    assert body.split("\n") == [
        "Amazon|positive|Fast delivery praised",
        "John Doe|N/A|No sentiment for person",
        "weather|mixed|Rain then sun",
    ]
    rows = mod.session.add_all.call_args.args[0]
    assert [(r.name, r.sentiment, r.video_name) for r in rows] == [
        ("Amazon", "positive", "folder/clip.mp4"),
        ("John Doe", "N/A", "folder/clip.mp4"),
        ("weather", "mixed", "folder/clip.mp4"),
    ]


@pytest.mark.parametrize("step, expected_sql", [
    ("store_sentiment_result", "DELETE FROM entities WHERE entities.video_name = %(video_name_1)s"),
    ("store_video_script_result", "DELETE FROM content WHERE content.video_name = %(video_name_1)s"),
])
def test_store_replaces_the_rows_of_an_earlier_run(mod, clients, step, expected_sql):
    an = make_analyzer(mod)
    an.entities = "A|positive|x\n"
    an.video_script = "0.0:Scene:a"
    an.call_embedding_llm = mock.Mock(return_value=[0.0] * 4)

    getattr(an, step)()

    names = [c[0] for c in mod.session.method_calls]
    assert names == ["execute", "add_all"]  # store() commits
    stmt = mod.session.execute.call_args.args[0]
    assert str(stmt.compile(dialect=mod.engine.dialect)) == expected_sql
    assert stmt.compile().params == {"video_name_1": "folder/clip.mp4"}


def test_store_sentiment_result_keeps_the_last_row_without_a_newline(mod, clients):
    an = make_analyzer(mod)
    an.entities = "A|positive|x\nB|negative|y"
    an.store_sentiment_result()
    body = clients("s3").put_object.call_args.kwargs["Body"]
    assert body.split("\n") == ["A|positive|x", "B|negative|y"]


def test_store_sentiment_result_fits_a_long_entity_name_into_its_column(mod, clients):
    an = make_analyzer(mod)
    long_name = "a very long entity name " * 10
    an.entities = f"{long_name}|neutral|x"
    an.store_sentiment_result()
    assert clients("s3").put_object.call_args.kwargs["Body"] == f"{long_name.strip()}|neutral|x"
    [row] = mod.session.add_all.call_args.args[0]
    assert row.name == long_name.strip()[:100] and len(row.name) == 100


def test_store_video_script_result_chunks_on_line_boundaries(mod, clients):
    an = make_analyzer(mod)
    an.embedding_storage_chunk_size = 40
    an.video_script = "\n".join(f"{i}.0:Scene:scene number {i}" for i in range(6))
    an.call_embedding_llm = mock.Mock(return_value=[0.0] * 4)

    an.store_video_script_result()

    clients("s3").put_object.assert_called_once_with(Body=an.video_script, Bucket="vus-bucket", Key="video_timeline/folder/clip.mp4.txt")
    chunks = [c.chunk for c in mod.session.add_all.call_args.args[0]]
    assert len(chunks) == an.call_embedding_llm.call_count > 1
    assert all(c.startswith("\n") or c.startswith("0.0") for c in chunks)


def test_store_video_script_chunk_without_newline(mod, clients):
    an = make_analyzer(mod)
    an.embedding_storage_chunk_size = 10
    an.video_script = "y" * 25
    an.call_embedding_llm = mock.Mock(return_value=[0.0] * 4)
    an.store_video_script_result()
    assert an.call_embedding_llm.call_count == 3


@pytest.mark.parametrize("length, parts", [(301, 2), (599, 2), (600, 2), (601, 3)])
def test_long_timelines_are_cut_into_parts_that_all_have_text(mod, clients, length, parts):
    """Parts start every chunk_size characters; counting with chunk_size - overlap added an empty last part."""
    an = scripted_analyzer(mod, "z" * length)
    an.video_script_chunk_size_for_summary_generation = 300
    an.video_script_chunk_overlap_for_summary_generation = 20
    an.video_script_chunk_size_for_entities_extraction = 300
    an.video_script_chunk_overlap_for_entities_extraction = 20
    an.generate_summary()
    an.extract_sentiment()
    calls = an.call_llm.call_args_list
    assert len(calls) == 2 * parts
    for call in calls:
        timeline = call.args[1].split("<Video Timeline>\n")[1].split("\n</Video Timeline>")[0]
        assert timeline.strip("z\n") == "" and "z" in timeline


@pytest.mark.parametrize("length, chunks", [(20, 2), (21, 3), (0, 1)])
def test_stored_chunks_have_no_empty_one_at_an_exact_multiple(mod, clients, length, chunks):
    an = make_analyzer(mod)
    an.embedding_storage_chunk_size = 10
    an.video_script = "y" * length
    an.call_embedding_llm = mock.Mock(return_value=[0.0] * 4)
    an.store_video_script_result()
    assert an.call_embedding_llm.call_count == chunks


def test_store_visual_captions_and_store_orchestration(mod, clients):
    an = make_analyzer(mod)
    an.combined_visual_captions = "0.0:Caption:hi"
    an.store_video_visual_captions()
    clients("s3").put_object.assert_called_once_with(Body="0.0:Caption:hi", Bucket="vus-bucket", Key="captions/folder/clip.mp4.txt")

    order = []
    for step in ("store_video_visual_captions", "store_video_script_result", "store_summary_result", "store_sentiment_result"):
        setattr(an, step, mock.Mock(side_effect=lambda s=step: order.append(s)))
    mod.session.commit.side_effect = lambda: order.append("commit")
    an.store()
    assert order == ["store_video_visual_captions", "store_video_script_result", "store_summary_result", "store_sentiment_result", "commit"]


def test_store_commits_nothing_when_a_later_step_fails(mod, clients):
    """A failure after the content rows were replaced must not leave them next to an old summary."""
    an = make_analyzer(mod)
    an.combined_visual_captions = "0.0:Caption:hi"
    an.video_script = "0.0:Scene:a"
    an.summary = "Summary"
    an.entities = "A|positive|x\n"
    an.call_embedding_llm = mock.Mock(side_effect=[[0.0] * 4, RuntimeError("ModelErrorException")])
    with pytest.raises(RuntimeError):
        an.store()
    assert mod.session.add_all.call_count == 1  # the new content rows, never committed
    mod.session.commit.assert_not_called()


# ------------------------------------------------------------ analyzer: Bedrock


def test_call_llm_sends_messages_and_does_not_leak_parameters(mod, clients):
    an = make_analyzer(mod)
    bedrock = clients("bedrock-runtime")
    bedrock.invoke_model.side_effect = lambda **kw: bedrock_body({"content": [{"text": "out"}]})

    assert an.call_llm("sys", "prompt", stop_sequences=["<Task>"]) == "out"
    first = json.loads(bedrock.invoke_model.call_args.kwargs["body"])
    assert first["system"] == "sys\n\n" + mod._siblings["analyzer"].NO_PREAMBLE_INSTRUCTION
    # Current Claude models reject assistant prefill and sampling parameters.
    assert first["messages"] == [{"role": "user", "content": "prompt"}]
    assert not {"temperature", "top_k", "top_p"} & set(first)
    assert first["stop_sequences"] == ["<Task>"]
    assert bedrock.invoke_model.call_args.kwargs["modelId"] == "balanced-model"

    an.call_llm("sys", "prompt", stop_sequences=["<Task>"])
    assert json.loads(bedrock.invoke_model.call_args.kwargs["body"])["stop_sequences"] == ["<Task>"]

    an.call_llm("sys", "prompt")
    assert json.loads(bedrock.invoke_model.call_args.kwargs["body"])["stop_sequences"] == []


@pytest.mark.parametrize(
    "answer,stored",
    [
        ("Here is the summary of the video:\n\nA girl walks.", "A girl walks."),
        ("  here are the entities I extracted:\nbird|positive|N/A", "bird|positive|N/A"),
        ("Sure, below is the answer:\nIt rains.", "It rains."),
        ("Certainly:\nDone.", "Done."),
        ("A girl walks. Here is: a dog.", "A girl walks. Here is: a dog."),
        ("Here is the summary of the video: it rains.", "it rains."),
        ("Sure! Here's the entity list: bird|positive|N/A", "bird|positive|N/A"),
        # "a list of ..." on the answer's own first line is content.
        ("Here is a list of the dishes cooked: pasta, risotto and soup.", "Here is a list of the dishes cooked: pasta, risotto and soup."),
        # Answers come in the video's language, so the preamble can too.
        ("Voici le résumé de la vidéo :\nUne fille marche.", "Une fille marche."),
        ("Aquí está el resumen del video:\n\nUna niña camina.", "Una niña camina."),
        ("以下は動画の要約です：\n少女が歩く。", "少女が歩く。"),
        # Content that only starts like a preamble is kept.
        ("Here is a girl: she walks.", "Here is a girl: she walks."),
        ("The video has three parts:", "The video has three parts:"),
        ("The video has three parts:\n1. A girl walks.\n2. A dragon.", "The video has three parts:\n1. A girl walks.\n2. A dragon."),
        ("Key moments:\n- the dragon", "Key moments:\n- the dragon"),
        # A first line ending with a colon is content unless it announces the answer.
        ("In this video a chef shows three ways to cook pasta:\nFirst he boils the water.",
         "In this video a chef shows three ways to cook pasta:\nFirst he boils the water."),
        ("Une fille marche dans la forêt :\nelle cherche un dragon.", "Une fille marche dans la forêt :\nelle cherche un dragon."),
        ("Hier ist die Zusammenfassung des Videos:\nEin Mädchen geht.", "Ein Mädchen geht."),
        # A heading that names no answer, or is followed by a list, is content.
        ("Here are the three key moments of the video:\n1. A girl walks.", "Here are the three key moments of the video:\n1. A girl walks."),
        ("以下の三つの場面：\n1. 少女が歩く。", "以下の三つの場面：\n1. 少女が歩く。"),
        ("Here is the list of entities:\nbird|positive|N/A", "bird|positive|N/A"),
        ("Here is how it works:\nThe presenter first opens the box.", "Here is how it works:\nThe presenter first opens the box."),
        ("以下是视频摘要：\n一个女孩在走路。", "一个女孩在走路。"),
        ("Voici les entités :\noiseau|positive|N/A", "oiseau|positive|N/A"),
        # A sentence that starts like "here is" in another language but names no answer is content.
        ("这是一段关于烹饪的视频，厨师展示了三种做意面的方法：\n首先他煮水。",
         "这是一段关于烹饪的视频，厨师展示了三种做意面的方法：\n首先他煮水。"),
        ("Voici une vidéo où un chef montre trois façons de cuisiner les pâtes :\nIl commence par l'eau.",
         "Voici une vidéo où un chef montre trois façons de cuisiner les pâtes :\nIl commence par l'eau."),
        ("Hier ist ein Koch zu sehen, der drei Gerichte kocht:\nZuerst kocht er Wasser.",
         "Hier ist ein Koch zu sehen, der drei Gerichte kocht:\nZuerst kocht er Wasser."),
        ("Here is the summary:\n- A girl walks.", "- A girl walks."),
        ("bird|positive|reason:\nB|negative|y", "bird|positive|reason:\nB|negative|y"),
        ("Sure Shot Inc|positive|reason: strong launch\nB|negative|y", "Sure Shot Inc|positive|reason: strong launch\nB|negative|y"),
        ("Certainly the key moment: the dragon.\nThen the desert.", "Certainly the key moment: the dragon.\nThen the desert."),
        # On one line, only a bare announcement goes; a sentence that names the answer stays.
        ("Here is an analysis of why it rains: the clouds are low.", "Here is an analysis of why it rains: the clouds are low."),
        ("Here are the summary statistics of each scene: 3 people, 2 cars.", "Here are the summary statistics of each scene: 3 people, 2 cars."),
        ("Here's the summary of this video: A girl walks.", "A girl walks."),
        ("Here is the analysis you asked for: it rains.", "it rains."),
        # "Sure, ..." that introduces content rather than announcing the answer stays.
        ("Sure, the three ways are:\nboil, bake and fry.", "Sure, the three ways are:\nboil, bake and fry."),
        ("Certainly, a girl and a dragon appear:\nthe girl first.", "Certainly, a girl and a dragon appear:\nthe girl first."),
        ("Sure, here's the summary:\nA girl walks.", "A girl walks."),
        ("Sure!:\nA girl walks.", "A girl walks."),
    ],
)
def test_call_llm_strips_a_leading_preamble_line(mod, clients, answer, stored):
    an = make_analyzer(mod)
    clients("bedrock-runtime").invoke_model.side_effect = lambda **kw: bedrock_body({"content": [{"text": answer}]})
    assert an.call_llm("sys", "prompt") == stored


def test_call_llm_skips_the_thinking_block_of_current_models(mod, clients):
    an = make_analyzer(mod)
    clients("bedrock-runtime").invoke_model.side_effect = lambda **kw: bedrock_body(
        {"content": [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": "A girl walks."}]}
    )
    assert an.call_llm("sys", "prompt") == "A girl walks."


def test_call_llm_retries_throttling_and_raises_other_errors(mod, clients):
    an = make_analyzer(mod)
    bedrock = clients("bedrock-runtime")
    bedrock.invoke_model.side_effect = [bedrock.exceptions.ThrottlingException(), bedrock_body({"content": [{"text": "ok"}]})]
    assert an.call_llm("s", "p") == "ok"
    time.sleep.assert_called_with(60)

    bedrock.invoke_model.side_effect = RuntimeError("denied")
    with pytest.raises(RuntimeError):
        an.call_llm("s", "p")


def test_call_embedding_llm(mod, clients):
    an = make_analyzer(mod)
    bedrock = clients("bedrock-runtime")
    bedrock.invoke_model.side_effect = [
        bedrock.exceptions.ThrottlingException(),
        {"body": io.BytesIO(json.dumps({"embeddings": [[1.0, 2.0, 3.0, 4.0]]}).encode())},
    ]
    assert an.call_embedding_llm("doc") == [1.0, 2.0, 3.0, 4.0]
    body = json.loads(bedrock.invoke_model.call_args.kwargs["body"])
    assert body == {"texts": ["doc"], "input_type": "search_document"}
    assert bedrock.invoke_model.call_args.kwargs["modelId"] == "embed-model"

    bedrock.invoke_model.side_effect = RuntimeError("denied")
    with pytest.raises(RuntimeError):
        an.call_embedding_llm("doc")


# ------------------------------------------------------------------- handler


def test_handler_wires_preprocessor_into_analyzer(mod, clients, monkeypatch):
    pre_instance = mock.MagicMock()
    pre_instance.run.return_value = ("objs", "scenes", "caps", "texts", "tr", "celebs", "faces")
    pre_cls = mock.Mock(return_value=pre_instance)
    an_instance = mock.MagicMock()
    an_cls = mock.Mock(return_value=an_instance)
    set_everywhere(monkeypatch, mod, "VideoPreprocessorBedrockVQA", pre_cls)
    set_everywhere(monkeypatch, mod, "VideoAnalyzerBedrock", an_cls)

    result = mod.handler()

    assert result == {"statusCode": 200, "body": json.dumps({"main_analyzer": "success"})}
    pre_kwargs = pre_cls.call_args.kwargs
    assert pre_kwargs["video_transcript_s3_path"] == "audio_transcript/source/folder/clip.mp4.txt"
    assert pre_kwargs["vqa_model_name"] == "vqa-model"
    pre_instance.wait_for_dependencies.assert_called_once()
    an_kwargs = an_cls.call_args.kwargs
    assert an_kwargs["video_name"] == "clip.mp4" and an_kwargs["video_path"] == "folder/clip.mp4"
    assert an_kwargs["visual_objects"] == "objs" and an_kwargs["faces"] == "faces"
    an_instance.run.assert_called_once()
    an_instance.store.assert_called_once()


def test_handler_logs_and_reraises(mod, clients, monkeypatch, caplog):
    set_everywhere(monkeypatch, mod, "VideoPreprocessorBedrockVQA", mock.Mock(side_effect=RuntimeError("boom")))
    with pytest.raises(RuntimeError), caplog.at_level("ERROR"):
        mod.handler()
    assert "Unexpected err=RuntimeError('boom')" in caplog.text


def test_detect_faces_without_any_celebrity_keeps_distinct_faces(mod, clients):
    rek = clients("rekognition")
    rek.recognize_celebrities.return_value = {"CelebrityFaces": [], "UnrecognizedFaces": [{}, {}]}
    rek.detect_faces.return_value = {"FaceDetails": [face_dict(low=10, high=15), face_dict(low=60, high=70, top=0.6)]}
    pre = make_pre(mod)
    pre._detect_faces_and_celebrities_at_timestamp([4000, b"x"])
    assert pre.celebrities == {}
    assert [f.age_low for f in pre.faces[4000]] == [10, 60]


def test_detect_faces_and_celebrities_no_warning_when_people_found(mod, clients, caplog):
    pre = make_pre(mod)
    pre.person_timestamps_millis = [0]
    pre.person_frame_bytes = [[0, b"a"]]
    pre._detect_faces_and_celebrities_at_timestamp = mock.Mock()
    with caplog.at_level("WARNING"):
        pre.detect_faces_and_celebrities()
    assert "before objects detection" not in caplog.text
    pre._detect_faces_and_celebrities_at_timestamp.assert_called_once_with([0, b"a"])
