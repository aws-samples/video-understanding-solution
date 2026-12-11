# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Custom resource that creates the Cognito admin user and invite message."""
from aws_cdk import (
    aws_cognito as _cognito,
    aws_iam as _iam,
    aws_lambda as _lambda,
    Duration,
    RemovalPolicy,
    CustomResource,
)
from aws_cdk.custom_resources import Provider
from cdk_nag import NagSuppressions


def create_admin_user(
    self,
    construct_id,
    admin_email_address,
    aws_account_id,
    aws_region,
    branch_name,
    ui_amplify_app,
    user_pool,
):
    """Custom resource that creates the Cognito admin user and invite message."""
    # Role for custom resource lambda to create Cognito admin user
    cognito_user_setup_role = _iam.Role(
        id="CognitoUserSetupLambdaCR",
        scope=self,
        role_name=f"{construct_id}-{aws_region}-cognito-setup",
        assumed_by=_iam.ServicePrincipal("lambda.amazonaws.com"),
        inline_policies={
            "CognitoUserSetupPolicy": _iam.PolicyDocument(
                statements=[
                    _iam.PolicyStatement(
                        actions=[
                            "cognito-idp:AdminCreateUser",
                            "cognito-idp:DescribeUserPool",
                            "cognito-idp:UpdateUserPool",
                            "cognito-idp:AdminDeleteUser"
                        ],
                        resources=[
                            f"arn:aws:cognito-idp:{aws_region}:{aws_account_id}:userpool/{user_pool.user_pool_id}",
                            #f"arn:aws:cognito-idp:{aws_region}:{aws_account_id}:userpool/{user_pool.user_pool_id/*"
                        ],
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

    # Suppress cdk_nag rule to allow using AWSLambdaBasicExecutionRole service managed role.
    NagSuppressions.add_resource_suppressions(cognito_user_setup_role, [
        { "id": 'AwsSolutions-IAM4', "reason": 'Allowing the use of AWSLambdaBasicExecutionRole service managed role'},
    ], True)

    cognito_user_setup_lambda = _lambda.Function(
        scope=self,
        id="CognitoUserSetupLambda",
        function_name=f"CognitoUserSetupLambda",
        runtime=_lambda.Runtime.PYTHON_3_15,
        code=_lambda.Code.from_asset("./lib/cognito_user_setup"),
        handler="index.on_event",
        role=cognito_user_setup_role,
        timeout=Duration.minutes(5),
    )

    cognito_user_setup_provider = Provider(
        scope=self,
        id="CognitoUserSetupCRProvider",
        provider_function_name=f"CognitoUserSetupCRProvider",
        on_event_handler=cognito_user_setup_lambda,
    )

    # Suppress cdk_nag rule for using not the latest runtime for non container Lambda, as this is managed by CDK Provider.
    # Also suppress it for using * in IAM policy and for using managed policy, as this is managed by CDK Provider.
    NagSuppressions.add_resource_suppressions(cognito_user_setup_provider, [
        { "id": 'AwsSolutions-L1', "reason": "The Lambda function's runtime is managed by CDK Provider. Solution is to update CDK version."},
        { "id": 'AwsSolutions-IAM4', "reason": 'The Lambda function is managed by Provider'},
        { "id": 'AwsSolutions-IAM5', "reason": 'The Lambda function is managed by Provider.'}
    ], True)

    # Declare the invite message on the user pool too. CloudFormation then sets it again whenever it
    # updates the pool; the custom resource runs only on create, so it cannot put it back.
    portal_url = f"https://{branch_name}.{ui_amplify_app.default_domain}"
    user_pool.node.default_child.admin_create_user_config = _cognito.CfnUserPool.AdminCreateUserConfigProperty(
        allow_admin_create_user_only=True,
        invite_message_template=_cognito.CfnUserPool.InviteMessageTemplateProperty(
            email_subject="Welcome to the video understanding solution",
            email_message=f"Hello {{username}}, welcome to video understanding solution. Your temporary password is {{####}}  The video understanding portal will be at {portal_url}",
            sms_message=f"Hello {{username}}. Temporary password is {{####}}  The video understanding portal will be at {portal_url}",
        ),
    )

    cognito_user_setup_custom_resource = CustomResource(
        scope=self,
        id=f"CognitoUserSetupCR",
        service_token=cognito_user_setup_provider.service_token,
        removal_policy=RemovalPolicy.DESTROY,
        resource_type="Custom::CognitoAdminUser",
        properties={
            "user_pool_id": user_pool.user_pool_id,
            "admin_email_address": admin_email_address,
            "url": portal_url
        }
    )
