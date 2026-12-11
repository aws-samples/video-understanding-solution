# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Bedrock Prompt Management prompt for frame-level visual extraction."""
import base64

from aws_cdk import (
    aws_iam as _iam,
    aws_lambda as _lambda,
    Duration,
    BundlingOptions,
    CustomResource,
)
from aws_cdk.custom_resources import Provider
from cdk_nag import NagSuppressions
from stack_components.constants import (
    visual_extraction_prompt_name, visual_extraction_prompt_variant_name, visual_extraction_prompt_version_description,
    default_visual_extraction_system_prompt, default_visual_extraction_task_prompt,
)


def create_prompts(
    self,
    construct_id,
    aws_region,
    configuration_parameters_ssm,
):
    """Bedrock Prompt Management prompt for frame-level visual extraction."""
    # Prompt storage infrastructure
    prompt_setup_role = _iam.Role(
        id="PromptSetupRole",
        scope=self,
        role_name=f"{construct_id}-{aws_region}-prompt-setup",
        assumed_by=_iam.ServicePrincipal("lambda.amazonaws.com"),
        inline_policies={
            "PromptSetupPolicy": _iam.PolicyDocument(
                statements=[
                    _iam.PolicyStatement(
                        # CreatePrompt has no resource-level permissions (Service Authorization Reference),
                        # so "*" is required. The conditions keep it to this deployment's region and to
                        # prompts created with the solution's tag and no other tag.
                        actions=["bedrock:CreatePrompt"],
                        resources=["*"],
                        conditions={
                            "StringEquals": {
                                "aws:RequestedRegion": aws_region,
                                "aws:RequestTag/Application": "VideoUnderstandingSolution",
                            },
                            "ForAllValues:StringEquals": {"aws:TagKeys": ["Application"]},
                        },
                        effect=_iam.Effect.ALLOW,
                    ),
                    _iam.PolicyStatement(
                        # Tagging the new prompt, in case CreatePrompt authorizes its tags separately.
                        actions=["bedrock:TagResource"],
                        resources=[f"arn:aws:bedrock:{aws_region}:{self.account}:prompt/*"],
                        conditions={
                            "StringEquals": {"aws:RequestTag/Application": "VideoUnderstandingSolution"},
                            "ForAllValues:StringEquals": {"aws:TagKeys": ["Application"]},
                        },
                        effect=_iam.Effect.ALLOW,
                    ),
                    # The Service Authorization Reference lists the prompt resource type for each of these,
                    # ListPrompts included (the Lambda passes promptIdentifier), so prompt/* matches them.
                    _iam.PolicyStatement(
                        actions=[
                            "bedrock:UpdatePrompt",
                            "bedrock:DeletePrompt",
                            "bedrock:CreatePromptVersion",
                            "bedrock:ListPrompts",
                            "bedrock:GetPrompt",
                        ],
                        resources=[f"arn:aws:bedrock:{aws_region}:{self.account}:prompt/*"],
                        effect=_iam.Effect.ALLOW,
                    ),
                    _iam.PolicyStatement(
                        actions=[
                            "ssm:GetParameter",
                            "ssm:PutParameter"
                        ],
                        resources=[configuration_parameters_ssm.parameter_arn],
                        effect=_iam.Effect.ALLOW,
                    )
                ]
            )
        },
        managed_policies=[
            _iam.ManagedPolicy.from_aws_managed_policy_name(
                "service-role/AWSLambdaBasicExecutionRole"
            )
        ],
    )

    NagSuppressions.add_resource_suppressions(prompt_setup_role, [
        { "id": 'AwsSolutions-IAM4', "reason": 'Allow using AWSLambdaBasicExecutionRole managed role'},
        { "id": 'AwsSolutions-IAM5', "reason": 'bedrock:CreatePrompt has no resource-level permissions (Service Authorization Reference), so it needs * and is limited to this region. The other prompt actions use this account and region prompt/* because the prompt ID is generated at create time.'}
    ], True)

    prompt_setup_lambda = _lambda.Function(
        scope=self,
        id="PromptSetupLambda",
        function_name=f"{construct_id}-prompt-setup",
        runtime=_lambda.Runtime.PYTHON_3_15,
        code=_lambda.Code.from_asset("./lib/prompt_setup_lambda",
            bundling= BundlingOptions(
                image= _lambda.Runtime.PYTHON_3_15.bundling_image,
                command= [
                    'bash',
                    '-c',
                    'pip install --platform manylinux2014_x86_64 --only-binary=:all: -r requirements.txt -t /asset-output && cp -au . /asset-output',
                ],
            )
        ),
        handler="index.on_event",
        role=prompt_setup_role,
        timeout=Duration.minutes(5),
    )

    prompt_setup_provider = Provider(
        scope=self,
        id="PromptSetupProvider",
        on_event_handler=prompt_setup_lambda,
    )

    NagSuppressions.add_resource_suppressions(prompt_setup_provider, [
        { "id": 'AwsSolutions-L1', "reason": "The Lambda function's runtime is managed by CDK Provider. Solution is to update CDK version."},
        { "id": 'AwsSolutions-IAM4', "reason": 'The Lambda function is managed by Provider'},
        { "id": 'AwsSolutions-IAM5', "reason": 'The Lambda function is managed by Provider.'}
    ], True)

    prompt_setup_custom_resource = CustomResource(
        scope=self,
        id="PromptSetup",
        service_token=prompt_setup_provider.service_token,
        properties={
            "visual_extraction_prompt_name": visual_extraction_prompt_name,
            "visual_extraction_prompt_version_description": visual_extraction_prompt_version_description,
            "visual_extraction_prompt_description": "The system prompt used to instruct the model to extract information from the video frames",
            "visual_extraction_prompt_variant_name": visual_extraction_prompt_variant_name,
            "visual_extraction_system_prompt_text": base64.b64encode(default_visual_extraction_system_prompt.encode('utf-8')).decode('utf-8'),
            "visual_extraction_task_prompt_text": base64.b64encode(default_visual_extraction_task_prompt.encode('utf-8')).decode('utf-8'),
            "configuration_parameter_name": configuration_parameters_ssm.parameter_name,
            # Not used by the function. A change to the default configuration makes CloudFormation
            # rewrite the parameter without the prompt, and this sends an Update that puts it back.
            "configuration_default_value": configuration_parameters_ssm.string_value,
        }
    )
