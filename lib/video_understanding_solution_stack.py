# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

from aws_cdk import (
    Stack,
    CfnOutput,
    Aspects,
)
from constructs import Construct
from cdk_nag import AwsSolutionsChecks, NagSuppressions

from stack_components.network import create_network
from stack_components.storage import create_storage
from stack_components.prompts import create_prompts
from stack_components.database import create_database
from stack_components.video_pipeline import create_video_pipeline
from stack_components.auth import create_auth
from stack_components.api import create_api
from stack_components.web_ui import create_web_ui
from stack_components.admin_user import create_admin_user
from stack_components.bedrock_access import invoke_model_statements


class VideoUnderstandingSolutionStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)
        
        aws_region = Stack.of(self).region
        aws_account_id = Stack.of(self).account
        def bedrock_invoke_statements(actions):
            return invoke_model_statements(actions, aws_region, aws_account_id)
        admin_email_address = self.node.try_get_context("email") 

        Aspects.of(self).add(AwsSolutionsChecks(verbose=True))

        private_subnets, private_with_egress_subnets, vpc = create_network(
            self,
            construct_id=construct_id,
        )

        configuration_parameters_ssm, new_video_uploaded_rule, video_bucket_s3 = create_storage(
            self,
            construct_id=construct_id,
        )

        create_prompts(
            self,
            construct_id=construct_id,
            aws_region=aws_region,
            configuration_parameters_ssm=configuration_parameters_ssm,
        )

        aurora_cluster_secret = create_database(
            self,
            construct_id=construct_id,
            private_subnets=private_subnets,
            private_with_egress_subnets=private_with_egress_subnets,
            vpc=vpc,
        )

        create_video_pipeline(
            self,
            construct_id=construct_id,
            aurora_cluster_secret=aurora_cluster_secret,
            aws_account_id=aws_account_id,
            aws_region=aws_region,
            bedrock_invoke_statements=bedrock_invoke_statements,
            configuration_parameters_ssm=configuration_parameters_ssm,
            new_video_uploaded_rule=new_video_uploaded_rule,
            private_with_egress_subnets=private_with_egress_subnets,
            video_bucket_s3=video_bucket_s3,
            vpc=vpc,
        )

        auth_role, identity_pool, user_pool, user_pool_client = create_auth(
            self,
            construct_id=construct_id,
            aws_region=aws_region,
            bedrock_invoke_statements=bedrock_invoke_statements,
            video_bucket_s3=video_bucket_s3,
        )

        create_api(
            self,
            construct_id=construct_id,
            aurora_cluster_secret=aurora_cluster_secret,
            aws_region=aws_region,
            bedrock_invoke_statements=bedrock_invoke_statements,
            private_with_egress_subnets=private_with_egress_subnets,
            user_pool=user_pool,
            vpc=vpc,
        )

        branch_name, ui_amplify_app = create_web_ui(
            self,
            auth_role=auth_role,
            aws_account_id=aws_account_id,
            aws_region=aws_region,
            identity_pool=identity_pool,
            user_pool=user_pool,
            user_pool_client=user_pool_client,
            video_bucket_s3=video_bucket_s3,
        )

        create_admin_user(
            self,
            construct_id=construct_id,
            admin_email_address=admin_email_address,
            aws_account_id=aws_account_id,
            aws_region=aws_region,
            branch_name=branch_name,
            ui_amplify_app=ui_amplify_app,
            user_pool=user_pool,
        )

        # Suppress CDK rule on request validator. This resource contains GET request which does not have payload. Query string validator is in place. However, the rule is activated if payload validator is not there (link to implementation https://github.com/cdklabs/cdk-nag/blob/main/src/rules/apigw/APIGWRequestValidation.ts). Hence disabling the rule.
        NagSuppressions.add_resource_suppressions_by_path(self, "/VideoUnderstandingStack/RestAPI/Resource", [
            { "id": 'AwsSolutions-APIG2', "reason": 'This resource contains GET request which does not have payload. Query string validator is in place. However, the rule is activated if payload validator is not there (link to implementation https://github.com/cdklabs/cdk-nag/blob/main/src/rules/apigw/APIGWRequestValidation.ts). Hence disabling the rule.'},
        ], True)

        # Suppress cdk_nag rule to allow using * in IAM policy for ECR and logs access
        NagSuppressions.add_resource_suppressions_by_path(self, "/VideoUnderstandingStack/AnalyzerExecutionRole/Resource", [
            { "id": 'AwsSolutions-IAM5', "reason": 'Allow to use * for ECR and logs access'}
        ], True)

        NagSuppressions.add_resource_suppressions_by_path(self, "/VideoUnderstandingStack/UIDeployPipeline/Role/DefaultPolicy/Resource", [
            { "id": "AwsSolutions-IAM5", "reason": "Pipeline requires these permissions for artifact management"}
        ])

        NagSuppressions.add_resource_suppressions_by_path(self, "/VideoUnderstandingStack/UIDeployPipeline/Source/S3Source/CodePipelineActionRole/DefaultPolicy/Resource", [
            {"id": "AwsSolutions-IAM5", "reason": "S3 Source action requires these permissions for artifact management"}
        ])

        NagSuppressions.add_resource_suppressions_by_path(self, "/VideoUnderstandingStack/UIDeployPipeline/DeployToAmplify/InvokeAmplifyDeploy/CodePipelineActionRole/DefaultPolicy/Resource", [
            {"id": "AwsSolutions-IAM5", "reason": "Amplify Deploy action requires these permissions for artifact management"}
        ])

        NagSuppressions.add_resource_suppressions_by_path(self, "/VideoUnderstandingStack/UIDeployPipeline/DeployToS3/S3Deploy/CodePipelineActionRole/DefaultPolicy/Resource", [
            {"id": "AwsSolutions-IAM5", "reason": "S3 Deploy action requires these permissions for artifact management"}
        ])

        NagSuppressions.add_resource_suppressions_by_path(self, "/VideoUnderstandingStack/AmplifyDeployRole/DefaultPolicy/Resource", [
            {"id": "AwsSolutions-IAM5", "reason": "The pipeline Lambda action grants codepipeline:PutJobSuccessResult and PutJobFailureResult, which have no resource-level permissions, on *. A Deny on the role keeps them to this region."}
        ])

        CfnOutput(self, "bucket_name", value=video_bucket_s3.bucket_name)
        CfnOutput(self, "web_portal_url", value=f"https://{branch_name}.{ui_amplify_app.default_domain}")