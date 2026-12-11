# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Aurora PostgreSQL Serverless v2 with pgvector, its secret and the schema setup."""
import json

from aws_cdk import (
    aws_iam as _iam,
    aws_ec2 as _ec2,
    aws_rds as _rds,
    aws_lambda as _lambda,
    aws_secretsmanager as _secretsmanager,
    Duration,
    BundlingOptions,
    RemovalPolicy,
    CustomResource,
)
from aws_cdk.custom_resources import Provider
from cdk_nag import NagSuppressions
from stack_components.constants import (
    content_table_name, database_name, embedding_dimension, entities_table_name,
    video_table_name,
)


def create_database(
    self,
    construct_id,
    private_subnets,
    private_with_egress_subnets,
    vpc,
):
    """Aurora PostgreSQL Serverless v2 with pgvector, its secret and the schema setup."""
    # Subnet group
    db_subnet_group = _rds.SubnetGroup(self, f"DBSubnetGroup",
       vpc = vpc,
       description = "Aurora subnet group",
       vpc_subnets = private_subnets,
       subnet_group_name= "Aurora subnet group"
    )

    # Creating security group to be used by Lambda function that rotates DB secret
    secret_rotation_security_group = _ec2.SecurityGroup(self, 'RotateDBSecurityGroup',
        security_group_name = f"{construct_id}-vectorDB-secret-rotator",
        vpc = vpc,
        allow_all_outbound = True,
        description = "Security group for Lambda function that rotates DB secret",
    )

    # Creating the database security group
    db_security_group = _ec2.SecurityGroup(self, "VectorDBSecurityGroup",
        security_group_name = f"{construct_id}-vectorDB",
        vpc = vpc,
        allow_all_outbound = True,
        description = "Security group for Aurora Serverless PostgreSQL",
    )

    db_security_group.add_ingress_rule(
        peer =db_security_group,
        connection =_ec2.Port(protocol=_ec2.Protocol("ALL"), string_representation="ALL"),
        description="Any in connection from self"
    )

    db_security_group.add_ingress_rule(
        peer =_ec2.Peer.ipv4(vpc.vpc_cidr_block),
        connection =_ec2.Port(protocol=_ec2.Protocol("TCP"), from_port=5432, to_port=5432, string_representation="tcp5432 PostgreSQL"),
        description="Postgresql port in from within the VPC"
    )

    db_security_group.add_ingress_rule(
      peer= _ec2.Peer.security_group_id(secret_rotation_security_group.security_group_id),
      connection=_ec2.Port.tcp(5432),
      description="Allow DB access from Lambda Functions that rotate Secrets"
    )

    # Create secret for use with Aurora Serverless
    aurora_cluster_username="clusteradmin"
    aurora_cluster_secret = _secretsmanager.Secret(self, "AuroraClusterCredentials",
      secret_name = f"{construct_id}-vectorDB-creds",
      description = "Aurora Cluster Credentials",
      generate_secret_string=_secretsmanager.SecretStringGenerator(
        exclude_characters ="\"@/\\ '",
        generate_string_key ="password",
        password_length =30,
        secret_string_template=json.dumps(
          {
            "username": aurora_cluster_username,
            "engine": "postgres"
          })),
    )
    aurora_cluster_secret.add_rotation_schedule(
      id="1",
      automatically_after=Duration.days(30),
      hosted_rotation=_secretsmanager.HostedRotation.postgre_sql_single_user(
        security_groups=[secret_rotation_security_group],
        vpc=vpc,
        vpc_subnets=private_with_egress_subnets
      )
    )
    self.db_secret_arn = aurora_cluster_secret.secret_full_arn
    self.db_secret_name = aurora_cluster_secret.secret_name
    aurora_cluster_credentials = _rds.Credentials.from_secret(aurora_cluster_secret, aurora_cluster_username)

    # Provisioning the Aurora Serverless database
    aurora_cluster = _rds.DatabaseCluster(self, f"{construct_id}AuroraDatabase",
      credentials= aurora_cluster_credentials,
      iam_authentication=True,
      engine= _rds.DatabaseClusterEngine.aurora_postgres(version=_rds.AuroraPostgresEngineVersion.VER_15_17),
      writer=_rds.ClusterInstance.serverless_v2("writer"),
      readers=[
        _rds.ClusterInstance.serverless_v2("reader1",  scale_with_writer=True),
      ],
      serverless_v2_min_capacity=0.5,
      serverless_v2_max_capacity=1,
      default_database_name=database_name,
      security_groups=[db_security_group],
      vpc=vpc,
      subnet_group=db_subnet_group,
      storage_encrypted=True,
      deletion_protection=True,
    )

    self.db_writer_endpoint = aurora_cluster.cluster_endpoint
    self.db_reader_endpoint = aurora_cluster.cluster_read_endpoint

    # Lambda for setting up database
    db_setup_event_handler = _lambda.Function(self, "DatabaseSetupHandler",
        function_name=f"{construct_id}-DatabaseSetupHandler",
        runtime=_lambda.Runtime.PYTHON_3_15,
        timeout=Duration.minutes(15),
        code=_lambda.Code.from_asset('./lib/db_setup_lambda',
            bundling= BundlingOptions(
              image= _lambda.Runtime.PYTHON_3_15.bundling_image,
              command= [
                'bash',
                '-c',
                'pip install --platform manylinux2014_x86_64 --only-binary=:all: -r requirements.txt -t /asset-output && cp -au . /asset-output',
              ],
            )
        ),
        # architecture = _lambda.Architecture.ARM_64,
        environment = {
            'DB_WRITER_ENDPOINT': self.db_writer_endpoint.hostname,
            'DATABASE_NAME': database_name,
            'VIDEO_TABLE_NAME': video_table_name,
            'ENTITIES_TABLE_NAME': entities_table_name,
            'CONTENT_TABLE_NAME': content_table_name,
            'SECRET_NAME': self.db_secret_name,
            "EMBEDDING_DIMENSION": str(embedding_dimension)
        },
        vpc=vpc,
        vpc_subnets=private_with_egress_subnets,
        handler='index.on_event'
    )

    # Suppress CDK nag rule to allow the use of AWS managed policies/roles AWSLambdaVPCAccessExecutionRole and AWSLambdaBasicExecutionRole
    NagSuppressions.add_resource_suppressions(db_setup_event_handler, [
        { "id": 'AwsSolutions-IAM4', "reason": 'Allow the use of AWS managed policies/roles AWSLambdaVPCAccessExecutionRole and AWSLambdaBasicExecutionRole'},
    ], True)

    # IAM Policy statement for the Lambda function that configures the database
    statement = _iam.PolicyStatement()
    statement.add_actions("secretsmanager:GetSecretValue")
    statement.add_resources(aurora_cluster_secret.secret_full_arn)
    db_setup_event_handler.add_to_role_policy(statement)


    provider = Provider(self, f'{construct_id}DatabaseSetupProvider', 
                on_event_handler=db_setup_event_handler)


    # Suppress cdk_nag rule for using not the latest runtime for non container Lambda, as this is managed by CDK Provider.
    # Also suppress it for using * in IAM policy and for using managed policy, as this is managed by CDK Provider.
    NagSuppressions.add_resource_suppressions(provider, [
        { "id": 'AwsSolutions-L1', "reason": "The Lambda function's runtime is managed by CDK Provider. Solution is to update CDK version."},
        { "id": 'AwsSolutions-IAM4', "reason": 'The Lambda function is managed by Provider'},
        { "id": 'AwsSolutions-IAM5', "reason": 'The Lambda function is managed by Provider.'}
    ], True)


    db_setup_custom_resource = CustomResource(
        scope=self,
        id='DatabaseSetup',
        service_token=provider.service_token,
        removal_policy=RemovalPolicy.DESTROY,
        resource_type="Custom::DatabaseSetupCustomResource"
    )

    db_setup_custom_resource.node.add_dependency(aurora_cluster)

    return aurora_cluster_secret
