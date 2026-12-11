"""Cognito user pool, client, identity pool and the web UI role."""
from aws_cdk import (
    aws_iam as _iam,
    aws_cognito as _cognito,
    Duration,
    RemovalPolicy,
)
from stack_components.constants import (
    entity_sentiment_folder, raw_folder, summary_folder, video_caption_folder,
    video_script_folder,
)


def create_auth(
    self,
    construct_id,
    aws_region,
    video_bucket_s3,
):
    """Cognito user pool, client, identity pool and the web UI role."""
    # Cognito User Pool
    user_pool = _cognito.UserPool(self, "UserPool",
        user_pool_name="video-understanding-user-pool",
        standard_attributes=_cognito.StandardAttributes(
            email=_cognito.StandardAttribute(
                required=True,
                mutable=True
            ),
        ),
        self_sign_up_enabled=False,
        sign_in_aliases= _cognito.SignInAliases(email=True),     
        removal_policy=RemovalPolicy.DESTROY,
        mfa=_cognito.Mfa.REQUIRED,
        mfa_second_factor=_cognito.MfaSecondFactor(
            sms=False,
            otp=True
        ),
        password_policy=_cognito.PasswordPolicy(
            min_length=12,
            require_lowercase=True,
            require_uppercase=True,
            require_digits=True,
            require_symbols=True,
            temp_password_validity=Duration.days(3)
        ),
         advanced_security_mode=_cognito.AdvancedSecurityMode.ENFORCED
    )

    # Cognito User Pool Client
    user_pool_client = _cognito.UserPoolClient(self, 'UserPoolClient',
        user_pool=user_pool,
        supported_identity_providers= [
            _cognito.UserPoolClientIdentityProvider.COGNITO,
        ],
    )

    # Cognito Identity Pool
    identity_pool = _cognito.CfnIdentityPool(self, 'IdentityPool',
        identity_pool_name= 'video-understanding-identity-pool',
        allow_unauthenticated_identities= False,
        cognito_identity_providers= [_cognito.CfnIdentityPool.CognitoIdentityProviderProperty(
            client_id= user_pool_client.user_pool_client_id,
            provider_name= user_pool.user_pool_provider_name,
        )],
    )

    # Cognito Role
    auth_role = _iam.Role(self, 'CognitoAuthRole',
        role_name=f"{construct_id}-{aws_region}-cognito-auth",
        assumed_by= _iam.FederatedPrincipal(
            'cognito-identity.amazonaws.com',
            {
              'StringEquals': {
                'cognito-identity.amazonaws.com:aud': identity_pool.ref,
              },
              'ForAnyValue:StringLike': {
                'cognito-identity.amazonaws.com:amr': 'authenticated',
              },
            },
            'sts:AssumeRoleWithWebIdentity',
         ),
         inline_policies={
            "WebUIPolicy": _iam.PolicyDocument(
                statements=[
                    _iam.PolicyStatement(
                        actions=["bedrock:InvokeModelWithResponseStream", "bedrock:InvokeModel"],
                        resources=[f"arn:aws:bedrock:{aws_region}::foundation-model/*"],
                        effect=_iam.Effect.ALLOW,
                    ),
                    _iam.PolicyStatement(
                        actions=["s3:GetObject", "s3:ListBucket"], 
                        resources=[
                            f"arn:aws:s3:::{video_bucket_s3.bucket_name}", 
                            f"arn:aws:s3:::{video_bucket_s3.bucket_name}/{raw_folder}/*",
                            f"arn:aws:s3:::{video_bucket_s3.bucket_name}/{video_script_folder}/*",
                            f"arn:aws:s3:::{video_bucket_s3.bucket_name}/{video_caption_folder}/*",
                            f"arn:aws:s3:::{video_bucket_s3.bucket_name}/{summary_folder}/*",
                            f"arn:aws:s3:::{video_bucket_s3.bucket_name}/{entity_sentiment_folder}/*"
                        ]
                    ),
                    _iam.PolicyStatement(
                        actions=["s3:PutObject", "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"], 
                        resources=[
                            f"arn:aws:s3:::{video_bucket_s3.bucket_name}/{raw_folder}/*",
                        ]
                    ),
                ]
            )
        },
    )

    # Identity pool auth role attachment
    auth_role_attachment = _cognito.CfnIdentityPoolRoleAttachment(
        self,
        'IdentityPoolAuthRoleAttachment',
        identity_pool_id= identity_pool.ref,
        roles= {
            "authenticated": auth_role.role_arn,
        },
        role_mappings= {
            "mapping": _cognito.CfnIdentityPoolRoleAttachment.RoleMappingProperty(
                type= 'Token',
                ambiguous_role_resolution= 'AuthenticatedRole',
                identity_provider= f"cognito-idp.{aws_region}.amazonaws.com/{user_pool.user_pool_id}:{user_pool_client.user_pool_client_id}",
            ),
        },
    )

    return auth_role, identity_pool, user_pool, user_pool_client
