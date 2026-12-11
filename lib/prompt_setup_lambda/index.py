# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

import base64
import functools
import json

import boto3

def on_event(event, context):
    print(event)
    request_type = event['RequestType'].lower()
    
    if request_type == 'create':
        return on_create(event)
    if request_type == 'update':
        return on_update(event)
    if request_type == 'delete':
        return on_delete(event)
    raise Exception(f"Invalid request type: {request_type}")

def on_create(event):
    return publish_prompt(event["ResourceProperties"])


# The properties that define the prompt. A change to any other property leaves the prompt alone.
PROMPT_PROPERTIES = [
    'visual_extraction_prompt_name', 'visual_extraction_prompt_description', 'visual_extraction_prompt_variant_name',
    'visual_extraction_system_prompt_text', 'visual_extraction_task_prompt_text',
    'visual_extraction_prompt_version_description', 'configuration_parameter_name',
]


def on_update(event):
    physical_id = event["PhysicalResourceId"]
    prompt_id, version_id = physical_id.split('|')
    props, old_props = event["ResourceProperties"], event.get("OldResourceProperties", {})
    if all(props.get(key) == old_props.get(key) for key in PROMPT_PROPERTIES):
        # The default prompt did not change. Keep the prompt and the version in the configuration as
        # they are, so a version the operator published in Prompt Management stays in use, and report
        # that version.
        configured = configured_prompt(props)
        if not configured.get('prompt_id'):
            # CloudFormation rewrote the configuration with its defaults (they changed), so it no longer
            # names a prompt. Point it back at the prompt's newest version: the physical ID keeps the first
            # version, and later updates publish newer ones. A configuration that names another prompt was
            # set on purpose and is left alone.
            configured = {'prompt_id': prompt_id, 'version_id': latest_version(prompt_id) or version_id}
            write_prompt_configuration(props, prompt_id, configured['version_id'])
        configured_version = configured.get('version_id') if configured.get('prompt_id') == prompt_id else None
        return {'PhysicalResourceId': physical_id,
                'Data': {'PromptId': prompt_id, 'VersionId': configured_version or version_id}}
    # The prompt name is fixed, so creating it again would fail with ConflictException. Update the
    # existing prompt and publish a new version. The physical ID stays the same, so CloudFormation
    # does not treat this as a replacement and delete the prompt afterwards.
    result = publish_prompt(props, prompt_id=prompt_id, old_props=old_props)
    result['PhysicalResourceId'] = physical_id
    return result


def configured_prompt(props):
    """The prompt entry of the solution's configuration, or {} if it has none."""
    ssm = boto3.client('ssm')
    try:
        config = json.loads(ssm.get_parameter(Name=props['configuration_parameter_name'])['Parameter']['Value'])
    except ssm.exceptions.ParameterNotFound:
        return {}
    return config.get('visual_extraction_prompt', {})


def latest_version(prompt_id):
    """The newest numbered version of the prompt, or None if it has none."""
    bedrock = boto3.client('bedrock-agent')
    versions = [summary['version']
                for page in bedrock.get_paginator('list_prompts').paginate(promptIdentifier=prompt_id)
                for summary in page['promptSummaries'] if summary['version'].isdigit()]
    return max(versions, key=int) if versions else None


def delete_oldest_unused_version(bedrock, prompt_id, version_in_use, stack_descriptions):
    """Delete the oldest numbered version this stack published, other than the one in use, if there is one.
    Versions someone else published are never deleted."""
    versions = sorted((summary['version']
                       for page in bedrock.get_paginator('list_prompts').paginate(promptIdentifier=prompt_id)
                       for summary in page['promptSummaries']
                       if summary['version'].isdigit() and summary['version'] != version_in_use
                       and summary.get('description') in stack_descriptions), key=int)
    if versions:
        bedrock.delete_prompt(promptIdentifier=prompt_id, promptVersion=versions[0])


def operator_version(bedrock, prompt_id, version_id, stack_descriptions):
    """True if the version was published by someone else, not by this stack (which gives each one its description)."""
    if not version_id or not str(version_id).isdigit():
        return False
    try:
        version = bedrock.get_prompt(promptIdentifier=prompt_id, promptVersion=str(version_id))
    except bedrock.exceptions.ResourceNotFoundException:
        return False
    return version.get('description') not in stack_descriptions


def write_prompt_configuration(props, prompt_id, version_id):
    """Point the solution's configuration at a prompt version, keeping the other settings."""
    ssm = boto3.client('ssm')
    try:
        config = json.loads(ssm.get_parameter(Name=props['configuration_parameter_name'])['Parameter']['Value'])
    except ssm.exceptions.ParameterNotFound:
        config = {}
    config['visual_extraction_prompt'] = {
        "prompt_id": prompt_id,
        "variant_name": props['visual_extraction_prompt_variant_name'],
        "version_id": version_id
    }
    ssm.put_parameter(
        Name=props['configuration_parameter_name'],
        Value=json.dumps(config),
        Type='String',
        Overwrite=True
    )


PROMPT_TAGS = {"Application": "VideoUnderstandingSolution"}


def publish_prompt(props, prompt_id=None, old_props=None):
    bedrock = boto3.client('bedrock-agent')

    # Base64 encode the prompts to safely handle special characters
    system_prompt = base64.b64decode(props['visual_extraction_system_prompt_text']).decode('utf-8')
    task_prompt = base64.b64decode(props['visual_extraction_task_prompt_text']).decode('utf-8')
    
    # Create the prompt, or update the existing one
    # A new prompt carries the tag that the role's CreatePrompt permission requires.
    write_prompt = (functools.partial(bedrock.create_prompt, tags=PROMPT_TAGS) if prompt_id is None
                    else functools.partial(bedrock.update_prompt, promptIdentifier=prompt_id))
    prompt = write_prompt(
        name=props['visual_extraction_prompt_name'],
        description=props['visual_extraction_prompt_description'],
        defaultVariant=props['visual_extraction_prompt_variant_name'],
        variants=[{
            'name': props['visual_extraction_prompt_variant_name'],
            'templateConfiguration': {
                'chat': {
                    'messages': [
                        {
                            'content': [
                                {
                                    'text': task_prompt
                                },
                            ],
                            'role': 'user'
                        },
                    ],
                    'system': [
                        {
                            'text': system_prompt
                        },
                    ]
                }
            },
            'templateType': 'CHAT'
        }]
    )
    
    # Create prompt version
    create_version = functools.partial(
        bedrock.create_prompt_version,
        promptIdentifier=prompt['id'],
        description=props['visual_extraction_prompt_version_description']
    )
    configured = configured_prompt(props)
    # A configuration that names another prompt, or a version of this one the operator published, was set
    # on purpose, so it is left alone. (Their published versions stay as they are; only DRAFT is replaced.)
    # Versions this stack published carry its version description, the current one or the one before
    # this update (the description is a prompt property, so changing it republishes too).
    stack_descriptions = {props['visual_extraction_prompt_version_description'],
                          (old_props or {}).get('visual_extraction_prompt_version_description')}
    points_elsewhere = (configured.get('prompt_id') not in (None, '', prompt['id'])
                        or operator_version(bedrock, prompt['id'], configured.get('version_id'), stack_descriptions))
    # The version the analyzer uses now, if it is one of this prompt's, must survive a cleanup.
    version_in_use = configured.get('version_id') if configured.get('prompt_id') == prompt['id'] else None
    try:
        prompt_version = create_version()['version']
    except bedrock.exceptions.ServiceQuotaExceededException:
        # A prompt holds a limited number of versions, and each change to the default prompt adds one.
        # Make room by deleting the oldest version that the configuration does not point at.
        delete_oldest_unused_version(bedrock, prompt['id'], version_in_use, stack_descriptions)
        prompt_version = create_version()['version']

    if not points_elsewhere:
        write_prompt_configuration(props, prompt['id'], prompt_version)
    
    return {
        'PhysicalResourceId': f"{prompt['id']}|{prompt_version}",
        'Data': {
            'PromptId': prompt['id'],
            'VersionId': prompt_version
        }
    }

def on_delete(event):
    physical_id = event['PhysicalResourceId']
    prompt_id, version_id = physical_id.split('|')
    bedrock = boto3.client('bedrock-agent')

    try:
        bedrock.delete_prompt(promptIdentifier=prompt_id)
    except:
        pass
    
    return {
        'PhysicalResourceId': physical_id
    }