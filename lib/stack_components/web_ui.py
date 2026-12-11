# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Web UI build (CodeBuild), deployment pipeline and Amplify hosting."""
import os

from aws_cdk import (
    aws_iam as _iam,
    aws_s3 as _s3,
    aws_s3_assets as _s3_assets,
    aws_lambda as _lambda,
    aws_codebuild as _codebuild,
    aws_codepipeline as _codepipeline,
    aws_codepipeline_actions as _codepipeline_actions,
    aws_amplify_alpha as _amplify,
    BundlingOptions,
    RemovalPolicy,
)
from cdk_nag import NagSuppressions
from stack_components.constants import (
    BASE_DIR, balanced_model_id, entity_sentiment_folder, fast_model_id,
    raw_folder, summary_folder, transcription_folder, video_caption_folder,
    video_script_folder, videos_api_resource,
)


def create_web_ui(
    self,
    auth_role,
    aws_account_id,
    aws_region,
    identity_pool,
    user_pool,
    user_pool_client,
    video_bucket_s3,
):
    """Web UI build (CodeBuild), deployment pipeline and Amplify hosting."""
    branch_name = "main"
    webui_path = f"{BASE_DIR}/webui/"
    webui_zip_file_name = [i for i in os.listdir(webui_path) if os.path.isfile(os.path.join(webui_path,i)) and i.startswith("ui_repo")][0]

    ui_asset = _s3_assets.Asset(self, "UIAsset", 
        path= f"{webui_path}{webui_zip_file_name}",
    )

    ui_artifacts_bucket = _s3.Bucket(self, "PipelineArtifactsBucket",
        removal_policy=RemovalPolicy.DESTROY,
        auto_delete_objects=True,
        encryption=_s3.BucketEncryption.S3_MANAGED,
        server_access_logs_prefix="access_logs/",
        enforce_ssl=True,
        block_public_access=_s3.BlockPublicAccess.BLOCK_ALL,
    )

    ui_artifacts_bucket.add_to_resource_policy(
        _iam.PolicyStatement(
            # Amplify lists and reads the built UI under a prefix of this bucket to deploy it (a BUCKET_PREFIX
            # deployment needs only these two actions), and only for an app in this account.
            actions=["s3:GetObject", "s3:ListBucket"],
            resources=[
                ui_artifacts_bucket.bucket_arn,
                f"{ui_artifacts_bucket.bucket_arn}/*"
            ],
            principals=[_iam.ServicePrincipal("amplify.amazonaws.com")],
            conditions={"StringEquals": {"aws:SourceAccount": aws_account_id}}
        )
    )

    build_project = _codebuild.Project(self, "UIBuild",
        environment=_codebuild.BuildEnvironment(
            build_image=_codebuild.LinuxBuildImage.STANDARD_7_0
        ),
        build_spec = _codebuild.BuildSpec.from_object({
            "version": "0.2",
            "phases": {
                "install": {
                    "runtime-versions": {"nodejs": "20"}
                },
                "pre_build": {
                    "commands": [
                        'node -e "console.log(\'Currently running Node.js \' + process.version)"',
                        "npm ci"
                    ]
                },
                "build": {
                    "commands": [
                        'sed -i "s|PLACEHOLDER_REGION|$REGION|g" ./src/aws-exports.js',
                        'sed -i "s|PLACEHOLDER_COGNITO_REGION|$REGION|g" ./src/aws-exports.js',
                        'sed -i "s|PLACEHOLDER_IDENTITY_POOL_ID|$AMPLIFY_IDENTITYPOOL_ID|g" ./src/aws-exports.js',
                        'sed -i "s|PLACEHOLDER_USER_POOL_ID|$AMPLIFY_USERPOOL_ID|g" ./src/aws-exports.js',
                        'sed -i "s|PLACEHOLDER_USER_POOL_WEB_CLIENT_ID|$AMPLIFY_WEBCLIENT_ID|g" ./src/aws-exports.js',
                        'sed -i "s|PLACEHOLDER_BUCKET_NAME|$BUCKET_NAME|g" ./src/aws-exports.js',
                        'sed -i "s|PLACEHOLDER_FAST_MODEL_ID|$FAST_MODEL_ID|g" ./src/aws-exports.js',
                        'sed -i "s|PLACEHOLDER_BALANCED_MODEL_ID|$BALANCED_MODEL_ID|g" ./src/aws-exports.js',
                        'sed -i "s|PLACEHOLDER_RAW_FOLDER|$RAW_FOLDER|g" ./src/aws-exports.js',
                        'sed -i "s|PLACEHOLDER_VIDEO_SCRIPT_FOLDER|$VIDEO_SCRIPT_FOLDER|g" ./src/aws-exports.js',
                        'sed -i "s|PLACEHOLDER_VIDEO_CAPTION_FOLDER|$VIDEO_CAPTION_FOLDER|g" ./src/aws-exports.js',
                        'sed -i "s|PLACEHOLDER_TRANSCRIPTION_FOLDER|$TRANSCRIPTION_FOLDER|g" ./src/aws-exports.js',
                        'sed -i "s|PLACEHOLDER_ENTITY_SENTIMENT_FOLDER|$ENTITY_SENTIMENT_FOLDER|g" ./src/aws-exports.js',
                        'sed -i "s|PLACEHOLDER_SUMMARY_FOLDER|$SUMMARY_FOLDER|g" ./src/aws-exports.js',
                        'sed -i "s|PLACEHOLDER_REST_API_URL|$REST_API_URL|g" ./src/aws-exports.js',
                        'sed -i "s|PLACEHOLDER_VIDEOS_API_RESOURCE|$VIDEOS_API_RESOURCE|g" ./src/aws-exports.js',
                        "npm run build"
                    ]
                }
            },
            "artifacts": {
                "base-directory": "build",
                "files": [
                    "**/*"
                ]
            }
        }),
        environment_variables={
            "AMPLIFY_USERPOOL_ID": _codebuild.BuildEnvironmentVariable(value=user_pool.user_pool_id),
            "AMPLIFY_WEBCLIENT_ID": _codebuild.BuildEnvironmentVariable(value=user_pool_client.user_pool_client_id),
            "REGION": _codebuild.BuildEnvironmentVariable(value=aws_region),
            "AMPLIFY_IDENTITYPOOL_ID": _codebuild.BuildEnvironmentVariable(value=identity_pool.ref),
            "BUCKET_NAME": _codebuild.BuildEnvironmentVariable(value=video_bucket_s3.bucket_name),
            "FAST_MODEL_ID": _codebuild.BuildEnvironmentVariable(value=fast_model_id),
            "BALANCED_MODEL_ID": _codebuild.BuildEnvironmentVariable(value=balanced_model_id),
            "RAW_FOLDER": _codebuild.BuildEnvironmentVariable(value=raw_folder),
            "VIDEO_SCRIPT_FOLDER": _codebuild.BuildEnvironmentVariable(value=video_script_folder),
            "VIDEO_CAPTION_FOLDER": _codebuild.BuildEnvironmentVariable(value=video_caption_folder),
            "TRANSCRIPTION_FOLDER": _codebuild.BuildEnvironmentVariable(value=transcription_folder),
            "ENTITY_SENTIMENT_FOLDER": _codebuild.BuildEnvironmentVariable(value=entity_sentiment_folder),
            "SUMMARY_FOLDER": _codebuild.BuildEnvironmentVariable(value=summary_folder),
            "REST_API_URL": _codebuild.BuildEnvironmentVariable(value=self.rest_api_url),
            "VIDEOS_API_RESOURCE": _codebuild.BuildEnvironmentVariable(value=videos_api_resource)
        }
    )

    # Suppress cdk_nag rule to allow * in the CodeBuild role
    NagSuppressions.add_resource_suppressions(build_project, [
        { "id": 'AwsSolutions-IAM5', "reason": 'The default CodeBuild role CDK generates: its log groups and report groups use the project name with a :* or -* suffix, and its S3 actions are limited to the pipeline artifacts bucket.'}
    ], True)
     # Suppress cdk_nag rule to allow using default S3 encryption on the build arfifact rather than using custom KMS key
    NagSuppressions.add_resource_suppressions(build_project, [
        { "id": 'AwsSolutions-CB4', "reason": 'The build artifact is the public web UI bundle, so the artifacts bucket uses S3 managed encryption rather than a customer managed KMS key.'}
    ], True)

    ui_amplify_app = _amplify.App(self, "VideoUnderstandingSolutionUIApp")
    main_branch = ui_amplify_app.add_branch(branch_name)

    amplify_deploy_role = _iam.Role(
        self, "AmplifyDeployRole",
        assumed_by=_iam.ServicePrincipal("lambda.amazonaws.com"),
        inline_policies={
            "AmplifyDeployPolicy": _iam.PolicyDocument(
                statements=[
                    _iam.PolicyStatement(
                        actions=[
                            "amplify:StartDeployment",
                        ],
                        resources=[
                            f"arn:aws:amplify:{aws_region}:{aws_account_id}:apps/{ui_amplify_app.app_id}/branches/{main_branch.branch_name}/*",
                        ]
                    )
                ]
            ),
            "AmplifyDeployAccessS3": _iam.PolicyDocument(
                statements=[
                    _iam.PolicyStatement(
                        actions=[
                            # The function only points Amplify at the build output; it never writes to the bucket.
                            "s3:GetObject",
                            "s3:ListBucket"
                        ],
                        resources=[
                            f"{ui_artifacts_bucket.bucket_arn}/*",
                            f"{ui_artifacts_bucket.bucket_arn}"
                        ]
                    )
                ]
            ),
            "CallCodePipeline": _iam.PolicyDocument(
                statements=[
                    _iam.PolicyStatement(
                        # The pipeline's Lambda invoke action grants the job result actions on "*": they have
                        # no resource-level permissions (Service Authorization Reference). This keeps them
                        # to this deployment's region.
                        effect=_iam.Effect.DENY,
                        actions=[
                            "codepipeline:PutJobSuccessResult",
                            "codepipeline:PutJobFailureResult"
                        ],
                        resources=["*"],
                        conditions={"StringNotEquals": {"aws:RequestedRegion": aws_region}},
                    )
                ]
            ),
        },
        managed_policies=[
            _iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaBasicExecutionRole")
        ]
    )

    NagSuppressions.add_resource_suppressions(amplify_deploy_role, [
        {
            "id": "AwsSolutions-IAM5", 
            "reason": "amplify:StartDeployment is limited to the main branch of this app; the /* covers its deployment jobs, whose IDs are created at deploy time. The CodePipeline job result actions have no resource-level permissions, so they use * and a Deny keeps them to this region.",
        }
    ])

    amplify_deploy_function = _lambda.Function(
        self, "AmplifyDeployFunction",
        runtime=_lambda.Runtime.PYTHON_3_15,
        handler="index.handler",
        code=_lambda.Code.from_asset('./lib/amplify_deploy_lambda',
            bundling= BundlingOptions(
            image= _lambda.Runtime.PYTHON_3_15.bundling_image,
            command= [
                'bash',
                '-c',
                'pip install --platform manylinux2014_x86_64 --only-binary=:all: -r requirements.txt -t /asset-output && cp -au . /asset-output',
            ],
            )
        ),  
        role=amplify_deploy_role,
        environment={
            "AMPLIFY_APP_ID": ui_amplify_app.app_id,
            "BRANCH_NAME": branch_name
        }
    )

    pipeline = _codepipeline.Pipeline(self, "UIDeployPipeline",
        artifact_bucket=ui_artifacts_bucket,
        stages=[
            _codepipeline.StageProps(
                stage_name="Source",
                actions=[
                    _codepipeline_actions.S3SourceAction(
                        action_name="S3Source",
                        bucket=ui_asset.bucket,
                        bucket_key=ui_asset.s3_object_key,
                        output=_codepipeline.Artifact("SourceOutput")
                    )
                ]
            ),
            _codepipeline.StageProps(
                stage_name="Build",
                actions=[
                    _codepipeline_actions.CodeBuildAction(
                        action_name="BuildAction",
                        project=build_project,
                        input=_codepipeline.Artifact("SourceOutput"),
                        outputs=[_codepipeline.Artifact("BuildOutput")]
                    )
                ]
            ),
            _codepipeline.StageProps(
                stage_name="DeployToS3",
                actions=[
                    _codepipeline_actions.S3DeployAction(
                        action_name="S3Deploy",
                        input=_codepipeline.Artifact("BuildOutput"),
                        bucket=ui_artifacts_bucket,
                        object_key="live",
                        extract=True
                    )
                ]
            ),
            _codepipeline.StageProps(
                stage_name="DeployToAmplify",
                actions=[
                    _codepipeline_actions.LambdaInvokeAction(
                        action_name="InvokeAmplifyDeploy",
                        lambda_=amplify_deploy_function,
                        user_parameters={
                            "bucket_name": ui_artifacts_bucket.bucket_name,
                            "prefix": "live"
                        }
                    )
                ]
            )
        ]
    )

    # Suppress cdk_nag rule to allow <Arn>* in the IAM policy as the video file names can vary
    NagSuppressions.add_resource_suppressions(auth_role, [
        { "id": 'AwsSolutions-IAM5', "reason": 'The <arn>* is needed in the IAM policy to allow variety of file names in S3 bucket.'}
    ], True)



    NagSuppressions.add_resource_suppressions(amplify_deploy_role, [
        { "id": 'AwsSolutions-IAM4', "reason": 'Allow using AWSLambdaBasicExecutionRole managed role'},
    ], True)

    return branch_name, ui_amplify_app
