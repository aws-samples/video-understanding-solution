"""REST API and the video search Lambda."""
from aws_cdk import (
    aws_iam as _iam,
    aws_lambda as _lambda,
    aws_apigateway as _apigw,
    aws_logs as _logs,
    Duration,
    BundlingOptions,
    RemovalPolicy,
)
from cdk_nag import NagSuppressions
from stack_components.constants import (
    database_name, embedding_dimension, embedding_model_id, video_search_by_summary_acceptable_embedding_distance,
    video_table_name, videos_api_resource,
)


def create_api(
    self,
    construct_id,
    aurora_cluster_secret,
    aws_region,
    private_with_egress_subnets,
    user_pool,
    vpc,
):
    """REST API and the video search Lambda."""
    # Log group for API Gateway REST API
    rest_access_log_group = _logs.LogGroup(self, "RestAPIAccessLogGroup", 
        log_group_name=f"{construct_id}-rest-api",
        removal_policy=RemovalPolicy.DESTROY,
    )

    # API Gateway REST API
    rest_api = _apigw.RestApi(self, 
                        'RestAPI', 
                        rest_api_name=f'{construct_id}RestAPI',
                        deploy_options=_apigw.StageOptions(
                            logging_level=_apigw.MethodLoggingLevel.ERROR,
                            access_log_destination=_apigw.LogGroupLogDestination(rest_access_log_group),
                            access_log_format=_apigw.AccessLogFormat.clf()
                        ),
                        cloud_watch_role=True
                        )

    self.rest_api = rest_api
    self.rest_api_url = rest_api.url

    # Suppress CDK rule to allow using AWS managed policy AmazonAPIGatewayPushToCloudWatchLogs
    NagSuppressions.add_resource_suppressions(rest_api, [
        { "id": 'AwsSolutions-IAM4', "reason": 'Allow using AWS managed policy AmazonAPIGatewayPushToCloudWatchLogs' },
    ], True)

    # Add "videos" resource in the API
    api_resource_videos = rest_api.root.add_resource(
        videos_api_resource,
        default_cors_preflight_options=_apigw.CorsOptions(
            allow_methods=['GET', 'OPTIONS'],
            allow_origins=_apigw.Cors.ALL_ORIGINS)
    )

    # Suppress CDK rule to allow OPTIONS be called without auth header
    # Suppress CDK rule to allow OPTIONS be called without auth header
    NagSuppressions.add_resource_suppressions(api_resource_videos, [
        { "id": 'AwsSolutions-COG4', "reason": 'Allow OPTIONS to be called without auth header' },
        { "id": 'AwsSolutions-APIG4', "reason": 'Allow OPTIONS to be called without auth header' }
    ], True)

    # Role for the main video analysis
    video_search_role = _iam.Role(
        id="VideoSearchRole",
        scope=self,
        role_name=f"{construct_id}-{aws_region}-video-search",
        assumed_by=_iam.ServicePrincipal("lambda.amazonaws.com"),
        inline_policies={
            "VideoSearchPolicy": _iam.PolicyDocument(
                statements=[
                    _iam.PolicyStatement(
                        actions=["bedrock:InvokeModel"],
                        resources=[f"arn:aws:bedrock:{aws_region}::foundation-model/*"],
                        effect=_iam.Effect.ALLOW,
                    ),
                    _iam.PolicyStatement(
                        actions=["secretsmanager:GetSecretValue"],
                        resources=[aurora_cluster_secret.secret_full_arn],
                        effect=_iam.Effect.ALLOW,
                    ),
                ]
            )
        },
        managed_policies=[
            _iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaBasicExecutionRole"),
            _iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaVPCAccessExecutionRole")
        ]
    )


    # Suppress CDK nag rule for using * in IAM policy since for flexibility in choosing Bedrock model.
    # Suppress CDK nag rule for using managed policy AWSLambdaVPCAccessExecutionRole and AWSLambdaBasicExecutionRole
    NagSuppressions.add_resource_suppressions(video_search_role, [
        { "id": 'AwsSolutions-IAM5', "reason": 'Allow  * in the resources string for flexibility in choosing Bedrock model' },
        { "id": 'AwsSolutions-IAM4', "reason": 'Allow  using managed policy AWSLambdaVPCAccessExecutionRole and AWSLambdaBasicExecutionRole' }
    ], True)

    # Define the Lambda function for video search
    videos_search_function = _lambda.Function(self, f'SearchLambda',
        role=video_search_role,
        function_name=f"{construct_id}-videos-search",
        handler='lambda-handler.handler',
        runtime=_lambda.Runtime.PYTHON_3_13,
        code=_lambda.Code.from_asset('./lib/videos_search',
            bundling= BundlingOptions(
            image= _lambda.Runtime.PYTHON_3_13.bundling_image,
            command= [
                'bash',
                '-c',
                'pip install --platform manylinux2014_x86_64 --only-binary=:all: -r requirements.txt -t /asset-output && cp -au . /asset-output',
            ],
            )
        ),  
        vpc=vpc,
        vpc_subnets=private_with_egress_subnets,
        timeout=Duration.minutes(2),
        memory_size=128,
        environment = {
                'DB_READER_ENDPOINT': self.db_reader_endpoint.hostname,
                'SECRET_NAME': self.db_secret_name,
                'DATABASE_NAME': database_name,
                'VIDEO_TABLE_NAME': video_table_name,
                'EMBEDDING_MODEL_ID': embedding_model_id,
                'EMBEDDING_DIMENSION': str(embedding_dimension),
                'ACCEPTABLE_EMBEDDING_DISTANCE': str(video_search_by_summary_acceptable_embedding_distance),
                'DISPLAY_PAGE_SIZE': str(25)
        }
    )
    # Add provisioned concurrency configuration
    videos_search_version = videos_search_function.current_version
    videos_search_alias = _lambda.Alias(
        self,
        "VideoSearchLambdaAlias",
        alias_name="dev",
        version=videos_search_version
    )
    # Configure provisioned concurrency
    videos_search_alias.add_auto_scaling(
        min_capacity=1,
        max_capacity=1
    )

    # Suppress CDK nag rule for using * in IAM policy since for flexibility in choosing Bedrock model and for calling routes in API Gateway WebSocket APIs
    # Suppress CDK nag rule for using managed policy AWSLambdaVPCAccessExecutionRole and AWSLambdaBasicExecutionRole
    NagSuppressions.add_resource_suppressions(videos_search_function, [
        { "id": 'AwsSolutions-IAM5', "reason": 'Allow  * in the resources string for flexibility in choosing Bedrock model' },
        { "id": 'AwsSolutions-IAM4', "reason": 'Allow  using managed policy AWSLambdaVPCAccessExecutionRole and AWSLambdaBasicExecutionRole' }
    ], True)

    # API Gateway - Lambda integration
    videos_search_function_integration = _apigw.LambdaIntegration(
        videos_search_function,
        integration_responses=[
            _apigw.IntegrationResponse(
                status_code="200",
                response_parameters={
                    'method.response.header.Access-Control-Allow-Origin': "'*'"
                }
            )
        ]
    )

    # Request validator for the "GET"" method
    videos_search_request_validator = _apigw.RequestValidator(self, "VideosSearchRequestValidator",
        rest_api=rest_api,
        request_validator_name="videos-search-request-validator",
        validate_request_body=False,
        validate_request_parameters=True
    )

    # Cognito auth for the API Gateway REST API
    auth = _apigw.CognitoUserPoolsAuthorizer(self, "VideosAuthorizer",
        cognito_user_pools=[user_pool]
    )

    # Add "GET" method to the API "videos" resource
    api_resource_videos.add_method(
        'GET', videos_search_function_integration,
        authorizer=auth,
        authorization_type=_apigw.AuthorizationType.COGNITO,
        method_responses=[
            _apigw.MethodResponse(
                status_code="200",
                response_parameters={
                    'method.response.header.Access-Control-Allow-Origin': True,
                    'method.response.header.Access-Control-Allow-Headers': True,
                    'method.response.header.Access-Control-Allow-Methods': True
                }
            )
        ],
        request_parameters={
            "method.request.querystring.page": True,
            "method.request.querystring.videoNameContains": False,
            "method.request.querystring.uploadedBetween": False,
            "method.request.querystring.about": False,
        },
        request_validator=videos_search_request_validator
    )

    """
    # API Gateway WebSocket
    ws_api = _apigw2.CfnApi(self, "WebSocketAPI",
        name=f"{construct_id}-ws-api",
        protocol_type="WEBSOCKET",
        route_selection_expression="$request.body.action"
    )
    self.ws_api = ws_api
    self.ws_api_endpoint = ws_api.attr_api_endpoint

    connect_route_key = "$connect"

    ws_connect_route = _apigw2.CfnRoute(self, "ConnectRoute",
        api_id=ws_api.attr_api_id,
        route_key=connect_route_key,
        authorization_type="AWS_IAM",
        operation_name="ConnectRoute"
    )
    """
