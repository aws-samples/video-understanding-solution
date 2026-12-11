# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Live end-to-end test: a real upload goes through the deployed pipeline and is found by the search API.

Needs a deployed stack and AWS credentials for its account. It is opt-in and never part of the default run:

    VUS_E2E=1 AWS_PROFILE=<profile> AWS_REGION=<region> pytest tests/e2e -m e2e

The test uploads the public Sintel trailer (CC BY 3.0, downloaded by fetch_test_video.py if missing), waits
for the Step Functions run, checks every analysis output, then signs in as a temporary Cognito user (password
+ TOTP MFA) and queries the REST API. It removes the user and the objects it created.
"""
import json
import os
import time
import urllib.error
import urllib.request
import uuid

import pytest

from tests.e2e import fetch_test_video, vus_e2e

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(os.environ.get("VUS_E2E") != "1", reason="set VUS_E2E=1 to run against a deployed stack"),
]


@pytest.fixture(scope="module")
def stack():
    return vus_e2e.stack_outputs()


@pytest.fixture(scope="module")
def processed_video(stack):
    name = f"e2e-{uuid.uuid4().hex[:8]}-sintel.mp4"
    started = time.time() - 5
    key = vus_e2e.upload_video(stack["bucket_name"], fetch_test_video.fetch(), name)
    try:
        execution = vus_e2e.wait_for_execution(stack["state_machine_arn"], key, started)
        yield {"name": name, "key": key, "execution": execution}
    finally:
        vus_e2e.delete_video(stack["bucket_name"], name)


@pytest.fixture(scope="module")
def id_token(stack):
    user = vus_e2e.create_test_user(stack["user_pool_id"], stack["user_pool_client_id"])
    try:
        yield vus_e2e.sign_in(stack["user_pool_id"], stack["user_pool_client_id"], user)["IdToken"]
    finally:
        vus_e2e.delete_test_user(stack["user_pool_id"], user["username"])


def get_json(url, token=None):
    request = urllib.request.Request(url, headers={"Authorization": token} if token else {})
    with urllib.request.urlopen(request, timeout=60) as response:  # nosec B310 - https URL of the deployed API
        return response.status, json.loads(response.read())


def test_pipeline_succeeds(processed_video):
    execution = processed_video["execution"]
    assert execution["status"] == "SUCCEEDED", execution.get("error") or execution.get("cause")


def test_pipeline_writes_all_outputs(stack, processed_video):
    outputs = vus_e2e.read_outputs(stack["bucket_name"], processed_video["name"])
    missing = [label for label, body in outputs.items() if not body]
    assert not missing, f"missing or empty outputs: {missing}"
    # Entities are "name|sentiment|reason" lines; the timeline and captions are "<seconds>:<text>" lines.
    assert any(line.count("|") >= 2 for line in outputs["entities"].splitlines())
    for label in ("video_timeline", "captions"):
        first = outputs[label].strip().splitlines()[0]
        assert float(first.split(":", 1)[0]) >= 0.0, (label, first)
    assert len(outputs["summary"].split()) >= 20


def test_search_api_requires_sign_in(stack):
    with pytest.raises(urllib.error.HTTPError) as error:
        get_json(vus_e2e.search_url(stack["rest_api_url"], page=0))
    assert error.value.code == 401


def test_search_api_finds_the_video(stack, processed_video, id_token):
    name = processed_video["name"]
    status, body = get_json(vus_e2e.search_url(stack["rest_api_url"], page=0, videoNameContains=name[:12]), id_token)
    assert status == 200 and body["videos"] == [name]

    status, body = get_json(vus_e2e.search_url(stack["rest_api_url"], page=0, videoNameContains="no-such-video-xyz"), id_token)
    assert status == 200 and body["videos"] == []

    summary = vus_e2e.read_outputs(stack["bucket_name"], name)["summary"]
    status, body = get_json(vus_e2e.search_url(stack["rest_api_url"], page=0, about=summary[:300]), id_token)
    assert status == 200 and name in body["videos"]
