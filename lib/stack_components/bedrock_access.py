# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""IAM statements for calling the Bedrock models this solution uses."""
from aws_cdk import aws_iam as _iam

from stack_components.constants import (
    balanced_model_id, embedding_model_id, fast_model_id, inference_profile_regions, model_id, vqa_model_id,
)


def invoke_model_statements(actions, aws_region, aws_account_id):
    """Allow the embedding model and the Claude "us." inference profiles the solution uses.

    A "us." inference profile sends each request to the model in one of the US regions it covers, and
    AWS can add US regions to a profile, so those Claude models are allowed in every US region, but only
    when the call comes through one of the profiles. Calling the models directly is not allowed.
    """
    profile_ids = sorted({model_id, vqa_model_id, fast_model_id, balanced_model_id})
    profiles = [f"arn:aws:bedrock:{aws_region}:{aws_account_id}:inference-profile/{p}" for p in profile_ids]
    foundation_models = [
        f"arn:aws:bedrock:{region}::foundation-model/{p.removeprefix('us.')}"
        for p in profile_ids for region in inference_profile_regions
    ]
    return [
        _iam.PolicyStatement(
            actions=actions,
            resources=[f"arn:aws:bedrock:{aws_region}::foundation-model/{embedding_model_id}", *profiles],
            effect=_iam.Effect.ALLOW,
        ),
        _iam.PolicyStatement(
            actions=actions,
            resources=foundation_models,
            conditions={"StringEquals": {"bedrock:InferenceProfileArn": profiles}},
            effect=_iam.Effect.ALLOW,
        ),
    ]
