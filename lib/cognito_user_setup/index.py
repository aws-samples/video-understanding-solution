# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

import time
import boto3

client = boto3.client("cognito-idp")

# DescribeUserPool fields that UpdateUserPool accepts. The older EmailVerificationMessage,
# EmailVerificationSubject and SmsVerificationMessage are left out: VerificationMessageTemplate
# carries the same text. UserPoolTags is left out too: CloudFormation manages the tags, including
# its reserved aws:cloudformation:* tags, and an update without them keeps them.
UPDATABLE_SETTINGS = [
    "Policies", "DeletionProtection", "LambdaConfig", "AutoVerifiedAttributes", "VerificationMessageTemplate",
    "SmsAuthenticationMessage", "UserAttributeUpdateSettings", "MfaConfiguration", "DeviceConfiguration",
    "EmailConfiguration", "SmsConfiguration", "AdminCreateUserConfig", "UserPoolAddOns",
    "AccountRecoverySetting", "PoolName", "UserPoolTier",
]

def on_event(event, context):
    # The event carries the admin email address, so log only the request type.
    print(f"Request type: {event['RequestType']}")
    request_type = event["RequestType"].lower()
    if request_type == "create":
        return on_create(event)
    if request_type == "update":
        return on_update(event)
    if request_type == "delete":
        return on_delete(event)
    raise Exception(f"Invalid request type: {request_type}")


def on_create(event):
    props = event["ResourceProperties"]
    print("Creating the admin user")
    
    user_pool = client.describe_user_pool(UserPoolId=props['user_pool_id'])['UserPool']
    
    user_pool['AdminCreateUserConfig'] = {}

    user_pool['AdminCreateUserConfig']['AllowAdminCreateUserOnly'] = True
    
    user_pool['AdminCreateUserConfig']['InviteMessageTemplate']= {}
    user_pool['AdminCreateUserConfig']['InviteMessageTemplate']['SMSMessage'] = f"Hello {{username}}. Temporary password is {{####}}  The video understanding portal will be at {props['url']}"
    user_pool['AdminCreateUserConfig']['InviteMessageTemplate']['EmailMessage'] = f"Hello {{username}}, welcome to video understanding solution. Your temporary password is {{####}}  The video understanding portal will be at {props['url']}"
    user_pool['AdminCreateUserConfig']['InviteMessageTemplate']['EmailSubject'] = 'Welcome to the video understanding solution'
    
    # UpdateUserPool resets every setting it is not given, such as threat protection and
    # email verification, so pass back everything the stack configured.
    settings = {key: user_pool[key] for key in UPDATABLE_SETTINGS if user_pool.get(key)}
    response = client.update_user_pool(UserPoolId=props['user_pool_id'], **settings)
    
    response = client.admin_create_user(
        UserPoolId=props['user_pool_id'],
        Username=props['admin_email_address'],
        UserAttributes=[
            {
                'Name': 'email',
                'Value': props['admin_email_address']
            },
        ],
        DesiredDeliveryMediums=['EMAIL'],
    )
    
    physical_id = "admincognitouser"
    
    return {"PhysicalResourceId": physical_id}


def on_update(event):
    props = event["ResourceProperties"]
    print(f"no op")

    return {"PhysicalResourceId": "admincognitouser"}

def on_delete(event):
    props = event["ResourceProperties"]
    print("Deleting the admin user")
    
    try:
        client.admin_delete_user(
            UserPoolId=props['user_pool_id'],
            Username=props['admin_email_address']
        )
    except (client.exceptions.UserNotFoundException, client.exceptions.ResourceNotFoundException):
        # Already gone (deleted by hand, or with the pool), so there is nothing left to delete.
        print("The admin user was already deleted")

    return {"PhysicalResourceId": None}
