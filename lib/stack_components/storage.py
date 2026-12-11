# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Configuration parameter, video bucket and the EventBridge rule for new uploads."""
import json

from aws_cdk import (
    aws_s3 as _s3,
    aws_events as _events,
    aws_ssm as _ssm,
    RemovalPolicy,
)
from cdk_nag import NagSuppressions
from stack_components.constants import (
    CONFIG_LABEL_DETECTION_ENABLED, CONFIG_TRANSCRIPTION_ENABLED, CONFIG_VISUAL_EXTRACTION_PROMPT, raw_folder,
)


def create_storage(
    self,
    construct_id,
):
    """Configuration parameter, video bucket and the EventBridge rule for new uploads."""
    # Parameter store for storing application configuration
    default_configuration_parameters = {
        CONFIG_LABEL_DETECTION_ENABLED: "1",
        CONFIG_TRANSCRIPTION_ENABLED: "1",
        CONFIG_VISUAL_EXTRACTION_PROMPT: {
            "prompt_id": "",  # Will be updated by custom resource
            "variant_name": "claude3",  # Default variant
            "version_id": ""  # Will be updated by custom resource
        }
    }
    default_configuration_parameters_json = json.dumps(default_configuration_parameters)
    configuration_parameters_ssm = _ssm.StringParameter(self, f"{construct_id}-configuration-parameters",
        parameter_name = f"{construct_id}-configuration",
        string_value = default_configuration_parameters_json
    )

    # S3 - Video bucket
    video_bucket_s3 = _s3.Bucket(
        self, 
        "video-understanding", 
        event_bridge_enabled=True,
        block_public_access=_s3.BlockPublicAccess.BLOCK_ALL,
        removal_policy=RemovalPolicy.DESTROY,
        #auto_delete_objects=True,
        cors=[_s3.CorsRule(
            allowed_headers=["*"],
            allowed_methods=[_s3.HttpMethods.PUT, _s3.HttpMethods.GET, _s3.HttpMethods.HEAD, _s3.HttpMethods.POST, _s3.HttpMethods.DELETE],
            allowed_origins=["*"],
            exposed_headers=["x-amz-server-side-encryption",
              "x-amz-request-id",
              "x-amz-id-2",
              "ETag",
              "x-amz-meta-foo"],
            max_age=3000
        )],
        server_access_logs_prefix="access_logs/",
        enforce_ssl=True     
    )

    # Add suppressions for using AWSLambdaBasicExecutionRole service managed role and for using * in the policy for bucket notification as both are managed by CDK
    NagSuppressions.add_resource_suppressions_by_path(self, "/VideoUnderstandingStack/BucketNotificationsHandler050a0587b7544547bf325f094a3db834/Role", [
        { "id": 'AwsSolutions-IAM4', "reason": 'Allow the bucket notification to use AWSLambdaBasicExecutionRole service managed role'},
        { "id": 'AwsSolutions-IAM5', "reason": 'Allow using * in the policy for bucket notification as this is managed by CDK. '}
    ], True)

    # EventBridge - Rule
    new_video_uploaded_rule = _events.Rule(
        self,
        f"{construct_id}-new-video-uploaded",
        event_pattern=_events.EventPattern(
            source=["aws.s3"],
            detail_type=["Object Created"],
            detail={
                "bucket": {
                    "name": _events.Match.exact_string(video_bucket_s3.bucket_name)
                },
                "object": {
                    "key": [{ "wildcard": f"{raw_folder}/*"}]
                },
            },
        ),
    )

    # Suppress cdk_nag rule to allow for using AWSLambdaBasicExecutionRole managed role/policy and for using <arn>* in the IAM policy since video file names can vary
    NagSuppressions.add_resource_suppressions(new_video_uploaded_rule, [
        { "id": 'AwsSolutions-IAM4', "reason": 'Allow using AWSLambdaBasicExecutionRole managed role/policy'},
        { "id": 'AwsSolutions-IAM5', "reason": 'Allow using <arn>* in the policy since video file names can vary'}
    ], True)

    return configuration_parameters_ssm, new_video_uploaded_rule, video_bucket_s3
