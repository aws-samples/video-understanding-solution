# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Celebrity, face and object findings collected from Amazon Rekognition."""
from typing import Self


class CelebrityFinding():
    celebrity_match_confidence_threshold: int = 97
    face_bounding_box_overlap_threshold: float = 0.1
    celebrity_emotion_confidence_threshold: int = 85
    celebrity_feature_confidence_threshold: int = 90

    def __init__(self, celebrity_dict: dict):
        self.name: str = celebrity_dict['Name']
        self.match_confidence: int = int(celebrity_dict['MatchConfidence'])
        self.top: float = float(celebrity_dict['Face']['BoundingBox']['Top'])
        self.top_display: str = str(round(self.top, 2))
        self.left: float = float(celebrity_dict['Face']['BoundingBox']['Left'])
        self.left_display: str = str(round(self.left, 2))
        self.height: float = float(celebrity_dict['Face']['BoundingBox']['Height'])
        self.height_display: str = str(round(self.height, 2))
        self.width: float = float(celebrity_dict['Face']['BoundingBox']['Width'])
        self.width_display: str = str(round(self.width, 2))

    def is_matching_face(self, bb_top:float , bb_left: float, bb_height: float, bb_width: float) -> bool:
        return (
            (abs(self.top - bb_top) <= self.face_bounding_box_overlap_threshold) and
            (abs(self.left - bb_left) <= self.face_bounding_box_overlap_threshold) and
            (abs(self.height - bb_height) <= self.face_bounding_box_overlap_threshold) and
            (abs(self.width - bb_width) <= self.face_bounding_box_overlap_threshold)
        )

    def display(self) -> str:
        display_string = f"Name is {self.name}. "
        display_string += f"The celeb's face is located at {self.left_display} of frame's width from left and {self.top_display} of frame's height from top, with face height of {self.height_display} of frame's height and face width of {self.width_display} of the frame's width. "

        return display_string


class FaceFinding():
    face_detection_confidence_threshold: int = 97
    face_feature_confidence_threshold: int = 97
    face_age_range_match_threshold: float = 3
    face_emotion_confidence_threshold: int = 85

    def __init__(self, face_dict: dict):
        self.confidence: int = int(face_dict['Confidence'])
        self.age_low: int = int(face_dict['AgeRange']['Low'])
        self.age_high: int = int(face_dict['AgeRange']['High'])
        self.top: float = float(face_dict['BoundingBox']['Top'])
        self.top_display: str = str(round(self.top, 2))
        self.left: float = float(face_dict['BoundingBox']['Left'])
        self.left_display: str = str(round(self.left, 2))
        self.height: float = float(face_dict['BoundingBox']['Height'])
        self.height_display: str = str(round(self.height, 2))
        self.width: float = float(face_dict['BoundingBox']['Width'])
        self.width_display: str = str(round(self.width, 2))
        self.beard: bool = bool(face_dict['Beard']['Value'])
        self.beard_confidence: int = int(face_dict['Beard']['Confidence'])
        self.eyeglasses: bool = bool(face_dict['Eyeglasses']['Value'])
        self.eyeglasses_confidence: int = int(face_dict['Eyeglasses']['Confidence'])
        self.eyesopen: bool = bool(face_dict['EyesOpen']['Value'])
        self.eyesopen_confidence: int = int(face_dict['EyesOpen']['Confidence'])
        self.sunglasses: bool = bool(face_dict['Sunglasses']['Value'])
        self.sunglasses_confidence: int = int(face_dict['Sunglasses']['Confidence'])
        self.mouthopen: bool = bool(face_dict['MouthOpen']['Value'])
        self.mouthopen_confidence: int = int(face_dict['MouthOpen']['Confidence'])
        self.mustache: bool = bool(face_dict['Mustache']['Value'])
        self.mustache_confidence: int = int(face_dict['Mustache']['Confidence'])
        self.gender: str = str(face_dict['Gender']['Value']).lower()
        self.gender_confidence: int = int(face_dict['Gender']['Confidence'])

    def is_duplicate(self, face_list: list[Self]) -> bool:
        found = False
        face_finding: Self
        for face_finding in face_list:
            if (abs(self.age_low - face_finding.age_low) <= self.face_age_range_match_threshold) and (abs(self.age_high - face_finding.age_high) <= self.face_age_range_match_threshold): found = True
        return found

    def display(self) -> str:
        display_string = f"The person is about {self.age_low} to {self.age_high} years old. "
        if self.gender_confidence >= self.face_feature_confidence_threshold:
            display_string += f"Identifed gender is {self.gender}. "
        if self.beard_confidence >= self.face_feature_confidence_threshold:
            display_string += "Person has beard. " if self.beard else "Person has no beard. "
        if self.mustache_confidence >= self.face_feature_confidence_threshold:
            display_string += "Person has mustache. " if self.mustache else "Person has no mustache. "
        if self.sunglasses_confidence >= self.face_feature_confidence_threshold:
            display_string += "Person wears sunglasses. " if self.sunglasses else "No sunglasses is identified. "
        if self.eyeglasses_confidence >= self.face_feature_confidence_threshold:
            display_string += "Person wears eyeglasses. " if self.eyeglasses else "Person does not wear eyeglasses. "
        if self.mouthopen_confidence >= self.face_feature_confidence_threshold:
            display_string += "At this moment, person's mouth is open, might be speaking. " if self.mouthopen else "At this moment, person's mouth is not opened. "
        if self.eyesopen_confidence >= self.face_feature_confidence_threshold:
            display_string += "Person's eyes are open. " if self.eyesopen else "At this moment, person's eyes are closed. "
        display_string += f"Person's face is located {self.left_display} of frame's width from left and {self.top_display} of frame's height from top, with face height of {self.height_display} of frame's height and face width {self.width_display} of frame's width. "
        
        return display_string


class ObjectFinding():
    confidence_score_threshold: float = 80.0
    top_n_threshold: int = 10
    def __init__(self, label: str, confidence_score: float):
        self.label: str = label
        self.confidence_score: float = confidence_score
    
    def display(self) -> str:
        return self.label
