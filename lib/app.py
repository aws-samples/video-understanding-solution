#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
import os

from aws_cdk import ( 
    App, Environment, Tags
)

from video_understanding_solution_stack import VideoUnderstandingSolutionStack


account=os.environ["CDK_DEPLOY_ACCOUNT"]
region=os.environ["CDK_DEPLOY_REGION"]
allowed_regions = ["us-east-1", "us-west-2"]

print(f"Account ID: {account}")
print(f"Region: {region}")

if region not in allowed_regions:
    message = f"Selected region is {region}. Please use only one of these regions {str(allowed_regions)}"
    # utils/destroy.sh sets VUS_DESTROY, so a stack an older version deployed elsewhere can still be removed.
    if os.environ.get("VUS_DESTROY") != "1":
        # Stop before synthesizing: the solution relies on models and features only available in these regions.
        raise SystemExit(message)
    print(message)


app = App()
vus_main_stack = VideoUnderstandingSolutionStack(app, "VideoUnderstandingStack", env=Environment(
    account=account,
    region=region
))
Tags.of(vus_main_stack).add("Application", "VideoUnderstandingSolution")

app.synth()