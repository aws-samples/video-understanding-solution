# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Helpers for end-to-end tests against a deployed VideoUnderstandingStack.

Configuration (environment variables):
  AWS_PROFILE / AWS_REGION   which account and region to use (the stack's region)
  VUS_STACK_NAME             CloudFormation stack name (default: VideoUnderstandingStack)

The helpers only create and delete what they own: one test user in the user pool and test video
objects under the raw folder of the video bucket.
"""
import base64
import hashlib
import hmac
import os
import secrets
import struct
import time
import urllib.parse

import boto3
from pycognito.aws_srp import AWSSRP
from pycognito.exceptions import SoftwareTokenMFAChallengeException

STACK_NAME = os.environ.get("VUS_STACK_NAME", "VideoUnderstandingStack")
RAW_FOLDER = "source"
OUTPUT_FOLDERS = {"summary": "summary", "entities": "entities", "video_timeline": "video_timeline", "captions": "captions"}


def _session():
    return boto3.session.Session()


def stack_outputs(stack_name=STACK_NAME):
    """Outputs and key physical resources of the deployed stack."""
    cfn = _session().client("cloudformation")
    stack = cfn.describe_stacks(StackName=stack_name)["Stacks"][0]
    outputs = {o["OutputKey"]: o["OutputValue"] for o in stack.get("Outputs", [])}
    # CDK drops the underscore from an output's ID, so the stack's "bucket_name" output is named "bucketname".
    for name in ("bucket_name", "web_portal_url"):
        outputs[name] = outputs[name.replace("_", "")]
    resources = {}
    for page in cfn.get_paginator("list_stack_resources").paginate(StackName=stack_name):
        for r in page["StackResourceSummaries"]:
            resources.setdefault(r["ResourceType"], []).append(r["PhysicalResourceId"])
    outputs["user_pool_id"] = resources["AWS::Cognito::UserPool"][0]
    outputs["user_pool_client_id"] = resources["AWS::Cognito::UserPoolClient"][0]
    outputs["rest_api_id"] = resources["AWS::ApiGateway::RestApi"][0]
    outputs["state_machine_arn"] = resources["AWS::StepFunctions::StateMachine"][0]
    region = _session().region_name
    outputs["rest_api_url"] = f"https://{outputs['rest_api_id']}.execute-api.{region}.amazonaws.com/prod"
    return outputs


# ------------------------------------------------------------------ TOTP (RFC 6238), for the MFA the pool enforces


def totp(secret_b32, at=None, step=30, digits=6):
    key = base64.b32decode(secret_b32 + "=" * (-len(secret_b32) % 8), casefold=True)
    counter = int((at if at is not None else time.time()) // step)
    mac = hmac.new(key, struct.pack(">Q", counter), hashlib.sha1).digest()
    offset = mac[-1] & 0x0F
    code = (struct.unpack(">I", mac[offset : offset + 4])[0] & 0x7FFFFFFF) % (10**digits)
    return str(code).zfill(digits)


def fresh_totp(secret_b32):
    """A code with at least 5 s of validity left, so it is not rejected for expiring in flight."""
    if 30 - time.time() % 30 < 5:
        time.sleep(30 - time.time() % 30 + 1)
    return totp(secret_b32)


# ------------------------------------------------------------------ test user


def _password_step(idp, user_pool_id, client_id, username, password):
    """SRP password verification (the app client allows SRP, as the web UI uses). Returns the next challenge."""
    srp = AWSSRP(username=username, password=password, pool_id=user_pool_id, client_id=client_id, client=idp)
    try:
        return srp.authenticate_user()
    except SoftwareTokenMFAChallengeException as challenge:
        return challenge.get_tokens()


def create_test_user(user_pool_id, client_id, email=None):
    """Create a confirmed user with a known password and TOTP MFA set up. Returns its credentials."""
    idp = _session().client("cognito-idp")
    email = email or f"vus-e2e-{secrets.token_hex(4)}@example.com"
    password = "E2e!" + secrets.token_urlsafe(12) + "9a"
    idp.admin_create_user(
        UserPoolId=user_pool_id,
        Username=email,
        UserAttributes=[{"Name": "email", "Value": email}, {"Name": "email_verified", "Value": "true"}],
        MessageAction="SUPPRESS",
    )
    try:
        idp.admin_set_user_password(UserPoolId=user_pool_id, Username=email, Password=password, Permanent=True)
        challenge = _password_step(idp, user_pool_id, client_id, email, password)
        assert challenge["ChallengeName"] == "MFA_SETUP", challenge.get("ChallengeName")
        association = idp.associate_software_token(Session=challenge["Session"])
        secret = association["SecretCode"]
        verified = idp.verify_software_token(Session=association["Session"], UserCode=fresh_totp(secret), FriendlyDeviceName="e2e")
        assert verified["Status"] == "SUCCESS"
        idp.respond_to_auth_challenge(
            ClientId=client_id, ChallengeName="MFA_SETUP", Session=verified["Session"], ChallengeResponses={"USERNAME": email}
        )
    except BaseException:
        # The caller only gets the user, and so can only delete it, once this returns.
        idp.admin_delete_user(UserPoolId=user_pool_id, Username=email)
        raise
    return {"username": email, "password": password, "totp_secret": secret}


def sign_in(user_pool_id, client_id, user):
    """Sign in with password + TOTP and return the Cognito tokens."""
    idp = _session().client("cognito-idp")
    first = _password_step(idp, user_pool_id, client_id, user["username"], user["password"])
    if first["ChallengeName"] != "SOFTWARE_TOKEN_MFA":
        raise AssertionError(first["ChallengeName"])
    time.sleep(30 - time.time() % 30 + 1)  # a TOTP code can be used once; wait for the next window
    tokens = idp.respond_to_auth_challenge(
        ClientId=client_id, ChallengeName="SOFTWARE_TOKEN_MFA", Session=first["Session"],
        ChallengeResponses={"USERNAME": user["username"], "SOFTWARE_TOKEN_MFA_CODE": totp(user["totp_secret"])},
    )
    return tokens["AuthenticationResult"]


def delete_test_user(user_pool_id, username):
    _session().client("cognito-idp").admin_delete_user(UserPoolId=user_pool_id, Username=username)


# ------------------------------------------------------------------ video processing


def upload_video(bucket, local_path, name):
    key = f"{RAW_FOLDER}/{name}"
    _session().client("s3").upload_file(str(local_path), bucket, key)
    return key


def wait_for_execution(state_machine_arn, video_key, started_after, timeout=1800):
    """Wait for the Step Functions execution triggered by the upload of video_key and return it."""
    sfn = _session().client("stepfunctions")
    deadline = time.time() + timeout
    while time.time() < deadline:
        for execution in sfn.list_executions(stateMachineArn=state_machine_arn, maxResults=50)["executions"]:
            if execution["startDate"].timestamp() < started_after:
                continue
            detail = sfn.describe_execution(executionArn=execution["executionArn"])
            if video_key not in detail.get("input", ""):
                continue
            if detail["status"] != "RUNNING":
                return detail
        time.sleep(15)
    raise TimeoutError(f"No finished execution for {video_key} within {timeout} s")


def read_outputs(bucket, name):
    s3 = _session().client("s3")
    results = {}
    for label, folder in OUTPUT_FOLDERS.items():
        try:
            body = s3.get_object(Bucket=bucket, Key=f"{folder}/{name}.txt")["Body"].read().decode()
        except s3.exceptions.NoSuchKey:
            body = None
        results[label] = body
    return results


def delete_video(bucket, name):
    """Delete the uploaded video and the files the pipeline wrote for it.

    This removes only S3 objects. The run also leaves its rows in the database (the videos,
    entities and content tables) and a finished Transcribe job, which Transcribe deletes after
    90 days. Delete those yourself if you need a clean stack; each run uses a new file name, so
    leftover rows never affect a later run.
    """
    s3 = _session().client("s3")
    keys = [f"{RAW_FOLDER}/{name}", f"audio_transcript/{RAW_FOLDER}/{name}.txt"]
    keys += [f"{folder}/{name}.txt" for folder in OUTPUT_FOLDERS.values()]
    s3.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": k} for k in keys], "Quiet": True})


def search_url(rest_api_url, **params):
    query = urllib.parse.urlencode({k: str(v) for k, v in params.items()}, quote_via=urllib.parse.quote)
    return f"{rest_api_url}/videos?{query}"
