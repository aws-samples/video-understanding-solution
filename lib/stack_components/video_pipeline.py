# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Preprocessing Lambda, Rekognition and Transcribe steps, ECS analyzer task and the Step Functions workflow."""
from aws_cdk import (
    aws_iam as _iam,
    aws_events as _events,
    aws_events_targets as _events_targets,
    aws_lambda as _lambda,
    aws_ecs as _ecs,
    aws_logs as _logs,
    aws_stepfunctions as _sfn,
    aws_stepfunctions_tasks as _sfn_tasks,
    Duration,
    BundlingOptions,
    RemovalPolicy,
    Size,
)
from aws_cdk.aws_ecr_assets import DockerImageAsset
from cdk_nag import NagSuppressions
from stack_components.constants import (
    BASE_DIR, CONFIG_LABEL_DETECTION_ENABLED, CONFIG_TRANSCRIPTION_ENABLED, content_table_name,
    database_name, embedding_dimension, embedding_model_id, entities_table_name,
    entity_sentiment_folder, frame_interval, model_id, raw_folder,
    summary_folder, transcription_folder, transcription_root_folder, video_caption_folder,
    video_script_folder, video_table_name, visual_objects_detection_confidence_threshold, vqa_model_id,
)


def create_video_pipeline(
    self,
    construct_id,
    aurora_cluster_secret,
    aws_account_id,
    aws_region,
    bedrock_invoke_statements,
    configuration_parameters_ssm,
    new_video_uploaded_rule,
    private_with_egress_subnets,
    video_bucket_s3,
    vpc,
):
    """Preprocessing Lambda, Rekognition and Transcribe steps, ECS analyzer task and the Step Functions workflow."""
    # Role for the preprocessing Lambda
    preprocessing_lambda_role = _iam.Role(
        id="PreprocessingLambdaRole",
        scope=self,
        role_name=f"{construct_id}-{aws_region}-preprocessing-lambda",
        assumed_by=_iam.ServicePrincipal("lambda.amazonaws.com"),
        inline_policies={
            "PreprocessingLambdaPolicy": _iam.PolicyDocument(
                statements=[
                    _iam.PolicyStatement(
                        actions=["secretsmanager:GetSecretValue"],
                        resources=[aurora_cluster_secret.secret_full_arn],
                        effect=_iam.Effect.ALLOW,
                    ),
                    _iam.PolicyStatement(
                        actions=["ssm:GetParameter"],
                        resources=[configuration_parameters_ssm.parameter_arn],
                        effect=_iam.Effect.ALLOW
                    )
                ]
            ),
        },
        managed_policies=[
            _iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaBasicExecutionRole"),
            _iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaVPCAccessExecutionRole")
        ],
    )


    # Suppress cdk_nag it for using * in IAM policy as reasonable in the resources and for using AWSLambdaBasicExecutionRole  and AWSLambdaVPCAccessExecutionRole managed role by AWS.
    NagSuppressions.add_resource_suppressions(preprocessing_lambda_role, [
        { "id": 'AwsSolutions-IAM4', "reason": 'Allow to use AWSLambdaBasicExecutionRole and AWSLambdaVPCAccessExecutionRole AWS managed service role'},
    ], True)


    # Lambda function to run the video preprocessing task
    preprocessing_lambda = _lambda.Function(self, "PreprocessingLambda",
        function_name=f"{construct_id}-preprocessing",
        handler='index.handler',
        runtime=_lambda.Runtime.PYTHON_3_15,
        code=_lambda.Code.from_asset('./lib/preprocessing_lambda', 
            bundling= BundlingOptions(
                image= _lambda.Runtime.PYTHON_3_15.bundling_image,
                command= [
                'bash',
                '-c',
                'pip install --platform manylinux2014_x86_64 --only-binary=:all: -r requirements.txt -t /asset-output && cp -au . /asset-output',
                ],
            )),
        role=preprocessing_lambda_role,                                    
        timeout=Duration.minutes(5),
        memory_size=128,
        vpc=vpc,
        vpc_subnets=private_with_egress_subnets,
        environment = {
            'DB_WRITER_ENDPOINT': self.db_writer_endpoint.hostname,
            'DATABASE_NAME': database_name,
            'VIDEO_TABLE_NAME': video_table_name,
            'SECRET_NAME': self.db_secret_name,
            'CONFIGURATION_PARAMETER_NAME': configuration_parameters_ssm.parameter_name,
            'EMBEDDING_DIMENSION': str(embedding_dimension)
        }
    )
    # Add provisioned concurrency configuration
    preprocessing_lambda_version = preprocessing_lambda.current_version
    preprocessing_lambda_alias = _lambda.Alias(
        self,
        "PreprocessingLambdaAlias",
        alias_name="dev",
        version=preprocessing_lambda_version
    )
    # Configure provisioned concurrency
    preprocessing_lambda_alias.add_auto_scaling(
        min_capacity=1,
        max_capacity=1
    )

    preprocessing_task = _sfn_tasks.LambdaInvoke(self, "CallPreprocessingLambda",
        # Call the alias, which has the provisioned concurrency, not $LATEST.
        lambda_function=preprocessing_lambda_alias,
        result_path="$.preprocessingResult",
    )

    preprocessing_task.add_retry(max_attempts=50, backoff_rate=3, interval=Duration.seconds(5))

    # Step function task to start the Rekognition label detection task to detect visual scenes
    start_rekognition_label_detection_sfn_task = _sfn_tasks.CallAwsService(
        self,
        "StartRekognitionLabelDetectionSfnTask",
        service="rekognition",
        action="startLabelDetection",
        parameters={
            "Video": {
                "S3Object": {
                    "Bucket": video_bucket_s3.bucket_name,
                    "Name.$": "$.videoS3Path",
                }
            },
            "MinConfidence": visual_objects_detection_confidence_threshold,
        },
        result_path="$.startLabelDetectionResult",
        iam_resources=["*"],
        additional_iam_statements=[
            _iam.PolicyStatement(
                actions=["s3:GetObject", "s3:ListBucket"], 
                resources=[
                    f"arn:aws:s3:::{video_bucket_s3.bucket_name}", 
                    f"arn:aws:s3:::{video_bucket_s3.bucket_name}/{raw_folder}/*"
                ]
            )
        ],
    )

    # Step function task to check the status of the Rekognition label detection task to detect visual scenes
    get_rekognition_label_detection_sfn_task = _sfn_tasks.CallAwsService(
        self,
        "GetRekognitionLabelDetectionSfnTask",
        service="rekognition",
        action="getLabelDetection",
        parameters={
            "JobId.$": "$.startLabelDetectionResult.JobId",
            "MaxResults": 1
        },
        result_path="$.labelDetectionResult",
        result_selector={
            "JobId.$": "$.JobId",
            "JobStatus.$": "$.JobStatus"
        },
        iam_resources=["*"],
    )

    label_detection_success = _sfn.Succeed(self, "Label detection is successful")
    label_detection_skipped = _sfn.Pass(self, "Label detection is skipped", result_path="$.labelDetectionResult", result=_sfn.Result.from_object({"JobId": ""}))
    label_detection_failure = _sfn.Pass(self, "Label detection is failed, but continuing anyway.")
    label_detection_choice = _sfn.Choice(self, "Label detection choice")
    label_detection_success_condition = _sfn.Condition.string_equals("$.labelDetectionResult.JobStatus", "SUCCEEDED")
    label_detection_failure_condition = _sfn.Condition.string_equals("$.labelDetectionResult.JobStatus", "FAILED")
    label_detection_wait = _sfn.Wait(self, "Label detection wait",time=_sfn.WaitTime.duration(Duration.seconds(30))).next(get_rekognition_label_detection_sfn_task)

    # Build the flow
    start_rekognition_label_detection_sfn_task.next(get_rekognition_label_detection_sfn_task).next(label_detection_choice)
    label_detection_choice.when(label_detection_success_condition, label_detection_success).when(label_detection_failure_condition,label_detection_failure).otherwise(label_detection_wait)

    # Step function task to start the Transcribe transcription task to extract human voice and transcribe it
    start_transcription_job_sfn_task = _sfn_tasks.CallAwsService(
        self,
        "StartTranscriptionJobSfnTask",
        service="transcribe",
        action="startTranscriptionJob",
        parameters={
            "Media": {
                "MediaFileUri.$": f"States.Format('s3://{video_bucket_s3.bucket_name}/{{}}', $.videoS3Path)"
            },
            "TranscriptionJobName.$": "$.eventId",
            # QuickTime (.mov) uses the same container as MP4, and Transcribe completes these jobs too.
            "MediaFormat": "mp4",
            "OutputBucketName": video_bucket_s3.bucket_name,
            "OutputKey.$": f"States.Format('{transcription_root_folder}/{{}}.txt', $.videoS3Path)",
            "Settings": {
                "ShowSpeakerLabels": True,    
                "MaxSpeakerLabels": 10
            },
            "IdentifyMultipleLanguages": True
        },
        result_path="$.startTranscriptionResult",
        iam_resources=[f"arn:aws:transcribe:{aws_region}:{aws_account_id}:transcription-job/*"],
        additional_iam_statements=[
            _iam.PolicyStatement(
                actions=["s3:GetObject", "s3:ListBucket"], 
                resources=[
                    f"arn:aws:s3:::{video_bucket_s3.bucket_name}", 
                    f"arn:aws:s3:::{video_bucket_s3.bucket_name}/{raw_folder}/*"
                ]
            ),
            _iam.PolicyStatement(
                actions=["s3:PutObject"], resources=[f"arn:aws:s3:::{video_bucket_s3.bucket_name}/{transcription_folder}/*"]
            )
        ],
    )

    # Step function task to check the status of the Transcribe job to transcribe human voice
    get_transcription_job_sfn_task = _sfn_tasks.CallAwsService(
        self,
        "GetTranscriptionJobSfnTask",
        service="transcribe",
        action="getTranscriptionJob",
        parameters={
            "TranscriptionJobName.$": "$.startTranscriptionResult.TranscriptionJob.TranscriptionJobName"
        },
        result_path="$.transcriptionResult",
        result_selector={
            "TranscriptionJobName.$": "$.TranscriptionJob.TranscriptionJobName",
            "TranscriptionJobStatus.$": "$.TranscriptionJob.TranscriptionJobStatus"
        },
        iam_resources=[f"arn:aws:transcribe:{aws_region}:{aws_account_id}:transcription-job/*"],
    )

    transcription_success = _sfn.Succeed(self, "Transcription is successful")
    transcription_failure = _sfn.Pass(self, "Transcription is failed, but continuing anyway.")
    transcription_skipped = _sfn.Pass(self, "Transcription is skipped", result_path="$.transcriptionResult", result=_sfn.Result.from_object({"TranscriptionJobName": ""}))
    transcription_choice = _sfn.Choice(self, "Transcription choice")
    transcription_success_condition = _sfn.Condition.string_equals("$.transcriptionResult.TranscriptionJobStatus", "COMPLETED")
    transcription_failure_condition = _sfn.Condition.string_equals("$.transcriptionResult.TranscriptionJobStatus", "FAILED")
    transcription_wait = _sfn.Wait(self, "Transcription wait",time=_sfn.WaitTime.duration(Duration.seconds(30))).next(get_transcription_job_sfn_task)

    # Build the flow
    start_transcription_job_sfn_task.next(get_transcription_job_sfn_task).next(transcription_choice)
    transcription_choice.when(transcription_success_condition, transcription_success).when(transcription_failure_condition, transcription_failure).otherwise(transcription_wait)

    # Define the parallel tasks for Rekognition and Transcribe.
    parallel_sfn = _sfn.Parallel(self, "StartVideoAnalysisParallelSfn")

    start_label_detection_choice = _sfn.Choice(self, "StartLabelDetectionChoice")
    start_label_detection_choice.when(_sfn.Condition.string_equals(f"$.preprocessingResult.Payload.body.{CONFIG_LABEL_DETECTION_ENABLED}", "1"), start_rekognition_label_detection_sfn_task).otherwise(label_detection_skipped)
    parallel_sfn = parallel_sfn.branch(start_label_detection_choice)

    start_transcription_choice = _sfn.Choice(self, "StartTranscriptionChoice")
    start_transcription_choice.when(_sfn.Condition.string_equals(f"$.preprocessingResult.Payload.body.{CONFIG_TRANSCRIPTION_ENABLED}", "1"), start_transcription_job_sfn_task).otherwise(transcription_skipped)
    parallel_sfn = parallel_sfn.branch(start_transcription_choice)

    # Chain parallel task after preprocessing lambda. A file that is not a supported video ends the
    # run with a clear error instead of a JSONPath error in the choices above.
    unsupported_video = _sfn.Fail(self, "Unsupported video file",
        error="UnsupportedVideoFile", cause="Only .mp4 and .mov videos are analyzed.")
    supported_video_choice = _sfn.Choice(self, "SupportedVideoChoice")
    supported_video_choice.when(
        _sfn.Condition.number_equals("$.preprocessingResult.Payload.statusCode", 400), unsupported_video
    ).otherwise(parallel_sfn)
    preprocessing_task.next(supported_video_choice)

    # Role for the main video analysis ECS task execution
    main_analyzer_execution_role = _iam.Role(
        id="AnalyzerExecutionRole",
        scope=self,
        role_name=f"{construct_id}-{aws_region}-main-analyzer-execution",
        assumed_by=_iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        inline_policies={
            "AllowECRAndLogsAccessPolicy": _iam.PolicyDocument(
                statements=[
                    # ContainerImage.from_docker_image_asset below grants ecr:GetAuthorizationToken (it has no
                    # resource-level permissions, so it is "*").
                    # Image pulls are granted on the analyzer image repository only, by
                    # ContainerImage.from_docker_image_asset below.
                    _iam.PolicyStatement(
                        actions=["logs:CreateLogStream", "logs:PutLogEvents"],
                        resources=[f"arn:aws:logs:{aws_region}:{aws_account_id}:log-group:{construct_id}-analyzer:*"],
                        effect=_iam.Effect.ALLOW,
                    ),
                ]
            )
        },
    )

    # Role for the main video analysis
    main_analyzer_role = _iam.Role(
        id="MainAnalyzerRole",
        scope=self,
        role_name=f"{construct_id}-{aws_region}-main-analyzer",
        assumed_by=_iam.ServicePrincipal("ecs-tasks.amazonaws.com"), #_iam.ServicePrincipal("lambda.amazonaws.com"),
        inline_policies={
            "MainAnalyzerPolicy": _iam.PolicyDocument(
                statements=[
                    *bedrock_invoke_statements(["bedrock:InvokeModel"]),
                    _iam.PolicyStatement(
                        actions=["bedrock:GetPrompt"],
                        resources=[f"arn:aws:bedrock:{aws_region}:{aws_account_id}:prompt/*"],
                        effect=_iam.Effect.ALLOW,
                    ),
                    _iam.PolicyStatement(
                        # These Rekognition actions have no resource-level permissions (Service Authorization
                        # Reference), so "*" is required. The condition keeps them to this deployment's region.
                        actions=["rekognition:GetLabelDetection", "rekognition:RecognizeCelebrities", "rekognition:DetectFaces"],
                        resources=["*"],
                        conditions={"StringEquals": {"aws:RequestedRegion": aws_region}},
                        effect=_iam.Effect.ALLOW,
                    ),
                    _iam.PolicyStatement(
                        actions=["transcribe:GetTranscriptionJob"],
                        resources=[f"arn:aws:transcribe:{aws_region}:{aws_account_id}:transcription-job/*"],
                        effect=_iam.Effect.ALLOW,
                    ),
                    _iam.PolicyStatement(
                        actions=["s3:GetObject", "s3:ListBucket"],
                        resources=[
                            video_bucket_s3.bucket_arn, 
                            video_bucket_s3.arn_for_objects(f"{transcription_folder}/*"),
                            video_bucket_s3.arn_for_objects(f"{raw_folder}/*")
                        ],
                        effect=_iam.Effect.ALLOW,
                    ),
                    _iam.PolicyStatement(
                        actions=["s3:PutObject"],
                        resources=[
                            video_bucket_s3.arn_for_objects(f"{summary_folder}/*"),
                            video_bucket_s3.arn_for_objects(f"{video_script_folder}/*"),
                            video_bucket_s3.arn_for_objects(f"{video_caption_folder}/*"),
                            video_bucket_s3.arn_for_objects(f"{entity_sentiment_folder}/*")
                        ],
                        effect=_iam.Effect.ALLOW,
                    ),
                    _iam.PolicyStatement(
                        actions=["secretsmanager:GetSecretValue"],
                        resources=[aurora_cluster_secret.secret_full_arn],
                        effect=_iam.Effect.ALLOW,
                    ),
                    _iam.PolicyStatement(
                        actions=["ssm:GetParameter"],
                        resources=[configuration_parameters_ssm.parameter_arn],
                        effect=_iam.Effect.ALLOW,
                    )
                ]
            )
        },
    )


    # Suppress cdk_nag it for using * in IAM policy as reasonable in the resources and for using AmazonECSTaskExecutionRolePolicy managed role by AWS.
    NagSuppressions.add_resource_suppressions(main_analyzer_role, [
        { "id": 'AwsSolutions-IAM5', "reason": 'Allow to use * for Rekognition read APIs which resources have to be *, and to use <arn>/* for Transcribe GetTranscriptionJob as the job name can vary'}
    ], True)

    # ECS cluster for main analyzer
    ecs_cluster = _ecs.Cluster(
        self,
        "ECSCluster",
        cluster_name=f"{construct_id}-ecs-cluster",
        enable_fargate_capacity_providers=True,
        vpc=vpc,
        container_insights_v2=_ecs.ContainerInsights.ENABLED
    )

    # Task definition for main analyzer
    analyzer_task_definition = _ecs.FargateTaskDefinition(self, "TaskDefinition",
        cpu=4096,
        memory_limit_mib=8192,
        task_role= main_analyzer_role,
        execution_role= main_analyzer_execution_role
    )

    # Log group for the container
    main_analyzer_log_group = _logs.LogGroup(self, "AnalyzerAccessLogGroup", 
        log_group_name=f"{construct_id}-analyzer",
        removal_policy=RemovalPolicy.DESTROY,
    )

    analyzer_container_definition = analyzer_task_definition.add_container("analyzer",
        image=_ecs.ContainerImage.from_docker_image_asset(
            DockerImageAsset(self, "AnalyzerImageBuild",
                directory=f"{BASE_DIR}/lib/main_analyzer/"
            ),
        ),
        memory_limit_mib=8192,
        logging=_ecs.LogDrivers.aws_logs(
            log_group=main_analyzer_log_group,
            stream_prefix="main",
            mode=_ecs.AwsLogDriverMode.NON_BLOCKING,
            max_buffer_size=Size.mebibytes(25)
        )

    )

    main_analyzer_task = _sfn_tasks.EcsRunTask(self, "CallMainAnalyzer",
        integration_pattern=_sfn.IntegrationPattern.RUN_JOB,
        cluster=ecs_cluster,
        task_definition=analyzer_task_definition,
        assign_public_ip=False,  # private subnets; outbound traffic goes through the NAT gateway
        launch_target=_sfn_tasks.EcsFargateLaunchTarget(
            platform_version=_ecs.FargatePlatformVersion.VERSION1_4
        ),
        subnets=private_with_egress_subnets,
        container_overrides=[_sfn_tasks.ContainerOverride(
            container_definition=analyzer_container_definition,
            environment=[
                _sfn_tasks.TaskEnvironmentVariable(name="VIDEO_S3_PATH", value=_sfn.JsonPath.string_at("$[0].videoS3Path")),
                _sfn_tasks.TaskEnvironmentVariable(name="LABEL_DETECTION_JOB_ID", value=_sfn.JsonPath.string_at("$[0].labelDetectionResult.JobId")),
                _sfn_tasks.TaskEnvironmentVariable(name="TRANSCRIPTION_JOB_NAME", value=_sfn.JsonPath.string_at("$[1].transcriptionResult.TranscriptionJobName")),
                _sfn_tasks.TaskEnvironmentVariable(name=CONFIG_LABEL_DETECTION_ENABLED, value=_sfn.JsonPath.string_at(f"$[0].preprocessingResult.Payload.body.{CONFIG_LABEL_DETECTION_ENABLED}")),
                _sfn_tasks.TaskEnvironmentVariable(name=CONFIG_TRANSCRIPTION_ENABLED, value=_sfn.JsonPath.string_at(f"$[0].preprocessingResult.Payload.body.{CONFIG_TRANSCRIPTION_ENABLED}")),
                _sfn_tasks.TaskEnvironmentVariable(name='CONFIG_PARAMETER_NAME', value= configuration_parameters_ssm.parameter_name),
                _sfn_tasks.TaskEnvironmentVariable(name='DATABASE_NAME', value= database_name),
                _sfn_tasks.TaskEnvironmentVariable(name='VIDEO_TABLE_NAME', value= video_table_name),
                _sfn_tasks.TaskEnvironmentVariable(name='ENTITIES_TABLE_NAME', value= entities_table_name),
                _sfn_tasks.TaskEnvironmentVariable(name='CONTENT_TABLE_NAME', value= content_table_name),
                _sfn_tasks.TaskEnvironmentVariable(name='SECRET_NAME', value= self.db_secret_name),
                _sfn_tasks.TaskEnvironmentVariable(name="EMBEDDING_DIMENSION", value=str(embedding_dimension)),
                _sfn_tasks.TaskEnvironmentVariable(name='DB_WRITER_ENDPOINT', value= self.db_writer_endpoint.hostname),
                _sfn_tasks.TaskEnvironmentVariable(name="EMBEDDING_MODEL_ID", value= embedding_model_id),
                _sfn_tasks.TaskEnvironmentVariable(name="MODEL_ID", value= model_id),
                _sfn_tasks.TaskEnvironmentVariable(name='VQA_MODEL_ID', value= vqa_model_id),
                _sfn_tasks.TaskEnvironmentVariable(name="BUCKET_NAME", value= video_bucket_s3.bucket_name),
                _sfn_tasks.TaskEnvironmentVariable(name="RAW_FOLDER", value= raw_folder),
                _sfn_tasks.TaskEnvironmentVariable(name="VIDEO_SCRIPT_FOLDER", value= video_script_folder),
                _sfn_tasks.TaskEnvironmentVariable(name="TRANSCRIPTION_FOLDER", value= transcription_folder),
                _sfn_tasks.TaskEnvironmentVariable(name="ENTITY_SENTIMENT_FOLDER", value= entity_sentiment_folder),
                _sfn_tasks.TaskEnvironmentVariable(name="SUMMARY_FOLDER", value= summary_folder),
                _sfn_tasks.TaskEnvironmentVariable(name="VIDEO_CAPTION_FOLDER", value= video_caption_folder),
                _sfn_tasks.TaskEnvironmentVariable(name='FRAME_INTERVAL', value= frame_interval)
            ]
        )],
    )
    # Chain the analysis step after the parallel step
    parallel_sfn.next(main_analyzer_task)

    # CloudWatch Log Group for the Step Functions
    sfn_log_group = _logs.LogGroup(self, "SFNLogGroup")

    # The video analysis Step Function
    video_analysis_sfn = _sfn.StateMachine(
        self,
        "StartVideoAnalysisSfn",
        definition_body=_sfn.DefinitionBody.from_chainable(preprocessing_task),
        logs=_sfn.LogOptions(
            destination=sfn_log_group,
            level=_sfn.LogLevel.ALL
        ),
        tracing_enabled=True
    )

    # The below added policy is needed because the default policy auto-created does not have the task revision portion in the resource ARN
    ecs_run_task_policy = _iam.PolicyStatement(
        actions=["ecs:RunTask"],
        resources=[analyzer_task_definition.task_definition_arn],
        effect=_iam.Effect.ALLOW,
    )
    video_analysis_sfn.add_to_role_policy(ecs_run_task_policy)

    # Rekognition label detection has no resource-level permissions, so the tasks above need "*".
    # This keeps those calls in the deployment region.
    video_analysis_sfn.add_to_role_policy(_iam.PolicyStatement(
        effect=_iam.Effect.DENY,
        actions=["rekognition:StartLabelDetection", "rekognition:GetLabelDetection"],
        resources=["*"],
        conditions={"StringNotEquals": {"aws:RequestedRegion": aws_region}},
    ))

    # Suppress cdk_nag rule for using * in IAM since the file name of the videos on S3 can be various.
    NagSuppressions.add_resource_suppressions(video_analysis_sfn, [
        { "id": 'AwsSolutions-IAM5', "reason": 'This is providing access to videos on S3 for AWS AI services and since the file name can vary, we need <Arn>/* in the IAM policy.'}
    ], True)

    # IAM Role for EventBridge to call Step Function
    event_bridge_role = _iam.Role(self, "EventBridgeRole",
        role_name=f"{construct_id}-{aws_region}-event-bridge",
        assumed_by=_iam.ServicePrincipal("events.amazonaws.com"),
        inline_policies={
            "EventBridgeTriggersStepFunctionPolicy": _iam.PolicyDocument(
                statements=[
                    _iam.PolicyStatement(
                        actions=[
                            "states:StartExecution",
                        ],
                        resources=[
                            video_analysis_sfn.state_machine_arn
                        ],
                        effect=_iam.Effect.ALLOW,
                    )
                ]
            )
        },
    )

    # Add target for EventBridge to trigger Step Function for videos
    new_video_uploaded_rule.add_target(
      _events_targets.SfnStateMachine(video_analysis_sfn,
        input= _events.RuleTargetInput.from_object({
          'detailType': _events.EventField.detail_type,
          'eventId': _events.EventField.from_path('$.id'),
          'videoS3Path': _events.EventField.from_path('$.detail.object.key'),
          'videoS3BucketName': _events.EventField.from_path('$.detail.bucket.name')
        }),
        role=event_bridge_role)
    )
