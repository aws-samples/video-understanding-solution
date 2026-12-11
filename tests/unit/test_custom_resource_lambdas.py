# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for the CloudFormation custom-resource and pipeline Lambdas."""
import base64
import json
from unittest import mock

import pytest

from psycopg2 import sql as pgsql

from tests.conftest import FAKE_DB_PASSWORD, load_module

# ---------------------------------------------------------------- db_setup_lambda

DB_ENV = {
    "DATABASE_NAME": "videos",
    "VIDEO_TABLE_NAME": "videos",
    "ENTITIES_TABLE_NAME": "entities",
    "CONTENT_TABLE_NAME": "content",
    "SECRET_NAME": "db-secret",
    "EMBEDDING_DIMENSION": "1024",
    "DB_WRITER_ENDPOINT": "writer.example.internal",
}


@pytest.fixture
def db_mod():
    return load_module("db_setup_lambda/index.py", DB_ENV)


@pytest.fixture
def pg(db_mod, monkeypatch):
    conn = mock.MagicMock(name="conn")
    connect = mock.Mock(return_value=conn)
    monkeypatch.setattr(db_mod.psycopg2, "connect", connect)
    secrets = mock.MagicMock()
    secrets.get_secret_value.return_value = {"SecretString": json.dumps({"username": "u", "password": FAKE_DB_PASSWORD})}
    monkeypatch.setattr(db_mod.boto3, "client", mock.Mock(return_value=secrets))
    return connect, conn


def render(statement):
    """Render a psycopg2.sql statement the way PostgreSQL sees it, without a connection."""
    if isinstance(statement, str):
        return statement
    if isinstance(statement, pgsql.Composed):
        return "".join(render(part) for part in statement.seq)
    if isinstance(statement, pgsql.Identifier):
        return ".".join('"' + s.replace('"', '""') + '"' for s in statement.strings)
    if isinstance(statement, pgsql.Literal):
        assert isinstance(statement.wrapped, int)
        return str(statement.wrapped)
    return statement.string  # pgsql.SQL


def executed_sql(conn):
    return [render(c.args[0]) for c in conn.cursor.return_value.execute.call_args_list]


def test_db_create_builds_schema_with_vector_columns(db_mod, pg):
    connect, conn = pg
    assert db_mod.on_event({"RequestType": "Create"}, None) == {"PhysicalResourceId": "VectorDBDatabaseSetup"}

    connect.assert_called_once_with(host="writer.example.internal", port=5432, user="u", password=FAKE_DB_PASSWORD,
                                    database="videos", connect_timeout=10)
    sql = executed_sql(conn)
    assert sql[0] == "CREATE EXTENSION IF NOT EXISTS vector;"
    assert any('CREATE TABLE IF NOT EXISTS "videos"' in s and "summary_embedding vector(1024)" in s for s in sql)
    assert any('CREATE TABLE IF NOT EXISTS "entities"' in s and 'REFERENCES "videos"(name)' in s for s in sql)
    assert any('CREATE TABLE IF NOT EXISTS "content"' in s and "chunk_embedding vector(1024)" in s for s in sql)
    assert sum("CREATE INDEX IF NOT EXISTS" in s for s in sql) == 3
    # Every statement is idempotent, so a repeated Create of the custom resource succeeds.
    assert all("IF NOT EXISTS" in s for s in sql if s.lstrip().startswith("CREATE"))
    conn.commit.assert_called_once()
    conn.close.assert_called_once()


def test_db_setup_quotes_table_names_and_requires_an_integer_dimension(db_mod, pg):
    _, conn = pg
    db = db_mod.Database(writer="w", database_name="videos", embedding_dimension="8")
    db.video_table_name = 'videos"; DROP'
    db.setup_vector_db("8")
    statements = executed_sql(conn)
    assert any('"videos""; DROP"' in s for s in statements)  # one quoted name, not a second statement
    with pytest.raises(ValueError):
        db.setup_vector_db("8); DROP")


def test_db_create_failure_fails_the_custom_resource_and_closes_connection(db_mod, pg):
    _, conn = pg
    conn.cursor.return_value.execute.side_effect = [None, RuntimeError("permission denied")]

    with pytest.raises(RuntimeError, match="permission denied"):
        db_mod.on_event({"RequestType": "Create"}, None)
    conn.close.assert_called_once()


def test_db_create_failure_before_connecting_still_raises(db_mod, pg):
    connect, _ = pg
    connect.side_effect = OSError("timeout")
    with pytest.raises(OSError):
        db_mod.on_event({"RequestType": "Create"}, None)


def test_db_setup_waits_for_a_writer_that_is_still_starting(db_mod, pg, monkeypatch):
    """A failure fails the first deployment, and the rollback cannot delete the protected cluster."""
    connect, conn = pg
    not_ready = db_mod.psycopg2.OperationalError("could not connect to server")
    connect.side_effect = [not_ready, not_ready, conn]
    sleep = mock.Mock()
    monkeypatch.setattr(db_mod.time, "sleep", sleep)

    assert db_mod.on_event({"RequestType": "Create"}, None) == {"PhysicalResourceId": "VectorDBDatabaseSetup"}
    assert connect.call_count == 3
    assert [c.args[0] for c in sleep.call_args_list] == [5, 10]


def test_db_setup_gives_up_after_its_attempts(db_mod, pg, monkeypatch):
    connect, _ = pg
    connect.side_effect = db_mod.psycopg2.OperationalError("could not connect to server")
    sleep = mock.Mock()
    monkeypatch.setattr(db_mod.time, "sleep", sleep)

    with pytest.raises(db_mod.psycopg2.OperationalError):
        db_mod.on_event({"RequestType": "Create"}, None)
    assert connect.call_count == 6
    assert [c.args[0] for c in sleep.call_args_list] == [5, 10, 20, 40, 80]
    assert sum(c.args[0] for c in sleep.call_args_list) + 6 * 10 < 15 * 60  # inside the function timeout


def test_db_credentials_are_fetched_once_and_reused(db_mod, pg):
    connect, _ = pg
    db = db_mod.Database(writer="w", database_name="videos", embedding_dimension="8")
    db.connect_for_writing()
    db.connect_for_writing()
    assert db_mod.boto3.client.return_value.get_secret_value.call_count == 1
    assert connect.call_count == 2


def test_db_setup_reuses_open_connection(db_mod, pg):
    connect, _ = pg
    db = db_mod.Database(writer="w", database_name="videos", embedding_dimension="8")
    db.connect_for_writing()
    assert db.setup_vector_db("8") is True
    assert connect.call_count == 1
    db.close_connection()
    assert db.conn is None
    db.close_connection()  # closing twice is safe
    assert db.conn is None


@pytest.mark.parametrize("request_type", ["Update", "Delete"])
def test_db_update_and_delete_are_no_ops(db_mod, pg, request_type):
    connect, _ = pg
    result = db_mod.on_event({"RequestType": request_type, "PhysicalResourceId": "old"}, None)
    assert result == {"PhysicalResourceId": "VectorDBDatabaseSetup"}
    connect.assert_not_called()


def test_db_invalid_request_type(db_mod):
    with pytest.raises(Exception, match="Invalid request type: bogus"):
        db_mod.on_event({"RequestType": "Bogus"}, None)


# ---------------------------------------------------------- cognito_user_setup

COGNITO_PROPS = {"user_pool_id": "pool-1", "admin_email_address": "admin@example.com", "url": "https://main.example.amplifyapp.com"}


@pytest.fixture
def cognito_mod():
    module = load_module("cognito_user_setup/index.py", {})
    module.client.describe_user_pool.return_value = {
        "UserPool": {"Policies": {"PasswordPolicy": {}}, "DeletionProtection": "INACTIVE", "MfaConfiguration": "ON"}
    }
    return module


def test_cognito_create_sets_invite_template_and_creates_admin(cognito_mod):
    result = cognito_mod.on_event({"RequestType": "Create", "ResourceProperties": COGNITO_PROPS}, None)

    assert result == {"PhysicalResourceId": "admincognitouser"}
    update = cognito_mod.client.update_user_pool.call_args.kwargs
    assert update["UserPoolId"] == "pool-1"
    assert update["MfaConfiguration"] == "ON"
    assert update["DeletionProtection"] == "INACTIVE"
    admin_cfg = update["AdminCreateUserConfig"]
    assert admin_cfg["AllowAdminCreateUserOnly"] is True
    template = admin_cfg["InviteMessageTemplate"]
    for message in (template["EmailMessage"], template["SMSMessage"]):
        assert "{username}" in message and "{####}" in message
        assert COGNITO_PROPS["url"] in message
    cognito_mod.client.admin_create_user.assert_called_once_with(
        UserPoolId="pool-1",
        Username="admin@example.com",
        UserAttributes=[{"Name": "email", "Value": "admin@example.com"}],
        DesiredDeliveryMediums=["EMAIL"],
    )


def test_cognito_create_keeps_the_pool_settings_it_does_not_change(cognito_mod):
    """UpdateUserPool resets every setting it is not given, such as threat protection and email verification."""
    pool = {
        "Id": "pool-1", "Arn": "arn:aws:cognito-idp:us-west-2:123456789012:userpool/pool-1", "CreationDate": "x",
        "Policies": {"PasswordPolicy": {"MinimumLength": 12}}, "DeletionProtection": "ACTIVE",
        "MfaConfiguration": "ON", "AutoVerifiedAttributes": ["email"],
        "UserPoolAddOns": {"AdvancedSecurityMode": "ENFORCED"}, "UserPoolTier": "PLUS",
        "AccountRecoverySetting": {"RecoveryMechanisms": [{"Priority": 1, "Name": "verified_email"}]},
        "EmailConfiguration": {"EmailSendingAccount": "COGNITO_DEFAULT"},
        "AdminCreateUserConfig": {"AllowAdminCreateUserOnly": True},
        "LambdaConfig": {},
        "UserPoolTags": {"Application": "VideoUnderstandingSolution", "aws:cloudformation:stack-name": "VUSE2E"},
    }
    cognito_mod.client.describe_user_pool.return_value = {"UserPool": pool}

    cognito_mod.on_event({"RequestType": "Create", "ResourceProperties": COGNITO_PROPS}, None)

    update = cognito_mod.client.update_user_pool.call_args.kwargs
    for key in ("Policies", "DeletionProtection", "MfaConfiguration", "AutoVerifiedAttributes", "UserPoolAddOns",
                "UserPoolTier", "AccountRecoverySetting", "EmailConfiguration"):
        assert update[key] == pool[key], key
    # Read-only fields are not accepted by UpdateUserPool, and empty values are left out. Tags belong to
    # CloudFormation (its aws: tags are reserved), and the Lambda role may not tag the pool.
    assert not {"Id", "Arn", "CreationDate", "LambdaConfig", "UserPoolTags"} & set(update)
    assert set(update) - {"UserPoolId"} <= set(cognito_mod.UPDATABLE_SETTINGS)


def test_cognito_does_not_log_the_admin_email_address(cognito_mod, capsys):
    for request_type in ("Create", "Delete"):
        cognito_mod.on_event({"RequestType": request_type, "ResourceProperties": COGNITO_PROPS}, None)
    out = capsys.readouterr().out
    assert "Request type: Create" in out
    assert COGNITO_PROPS["admin_email_address"] not in out


def test_cognito_update_is_a_no_op(cognito_mod):
    result = cognito_mod.on_event({"RequestType": "Update", "ResourceProperties": COGNITO_PROPS}, None)
    assert result == {"PhysicalResourceId": "admincognitouser"}
    cognito_mod.client.admin_create_user.assert_not_called()


def test_cognito_delete_removes_admin(cognito_mod):
    result = cognito_mod.on_event({"RequestType": "Delete", "ResourceProperties": COGNITO_PROPS}, None)
    assert result == {"PhysicalResourceId": None}
    cognito_mod.client.admin_delete_user.assert_called_once_with(UserPoolId="pool-1", Username="admin@example.com")


@pytest.mark.parametrize("gone", ["UserNotFoundException", "ResourceNotFoundException"])
def test_cognito_delete_succeeds_when_the_admin_user_is_already_gone(cognito_mod, gone):
    """An admin deleted by hand, or with the pool, must not leave the stack in DELETE_FAILED."""
    exceptions = cognito_mod.client.exceptions
    exceptions.UserNotFoundException = type("UserNotFoundException", (Exception,), {})
    exceptions.ResourceNotFoundException = type("ResourceNotFoundException", (Exception,), {})
    cognito_mod.client.admin_delete_user.side_effect = getattr(exceptions, gone)("gone")
    result = cognito_mod.on_event({"RequestType": "Delete", "ResourceProperties": COGNITO_PROPS}, None)
    assert result == {"PhysicalResourceId": None}


def test_cognito_invalid_request_type(cognito_mod):
    with pytest.raises(Exception, match="Invalid request type: nope"):
        cognito_mod.on_event({"RequestType": "Nope", "ResourceProperties": COGNITO_PROPS}, None)


# ------------------------------------------------------------- prompt_setup_lambda


def b64(text):
    return base64.b64encode(text.encode()).decode()


PROMPT_PROPS = {
    "visual_extraction_system_prompt_text": b64('System with "quotes" & {braces}'),
    "visual_extraction_task_prompt_text": b64("Describe the frame.\nReturn JSON."),
    "visual_extraction_prompt_name": "vus-visual-extraction-prompt",
    "visual_extraction_prompt_description": "desc",
    "visual_extraction_prompt_variant_name": "claude3",
    "visual_extraction_prompt_version_description": "Default version",
    "configuration_parameter_name": "vus-config",
}


@pytest.fixture
def prompt_env():
    factory_clients = {}

    def client(name, *a, **k):
        if name not in factory_clients:
            c = mock.MagicMock(name=name)
            c.exceptions.ParameterNotFound = type("ParameterNotFound", (Exception,), {})
            c.exceptions.ServiceQuotaExceededException = type("ServiceQuotaExceededException", (Exception,), {})
            factory_clients[name] = c
        return factory_clients[name]

    module = load_module("prompt_setup_lambda/index.py", {})
    with mock.patch.object(module.boto3, "client", side_effect=client):
        bedrock = client("bedrock-agent")
        bedrock.create_prompt.return_value = {"id": "PROMPT123"}
        bedrock.create_prompt_version.return_value = {"version": "1"}
        # Versions this stack published carry its version description.
        bedrock.get_prompt.return_value = {"description": "Default version"}
        # No numbered versions by default, so a restore falls back to the version in the physical ID.
        bedrock.get_paginator.return_value.paginate.return_value = [{"promptSummaries": [{"version": "DRAFT"}]}]
        yield module, bedrock, client("ssm")


def test_prompt_create_publishes_prompt_and_merges_config(prompt_env):
    module, bedrock, ssm = prompt_env
    ssm.get_parameter.return_value = {"Parameter": {"Value": json.dumps({"label_detection_enabled": "1"})}}

    result = module.on_event({"RequestType": "Create", "ResourceProperties": PROMPT_PROPS}, None)

    assert result == {"PhysicalResourceId": "PROMPT123|1", "Data": {"PromptId": "PROMPT123", "VersionId": "1"}}
    created = bedrock.create_prompt.call_args.kwargs
    variant = created["variants"][0]
    chat = variant["templateConfiguration"]["chat"]
    assert chat["system"][0]["text"] == 'System with "quotes" & {braces}'
    assert chat["messages"][0] == {"content": [{"text": "Describe the frame.\nReturn JSON."}], "role": "user"}
    assert created["defaultVariant"] == variant["name"] == "claude3"
    # The role may create a prompt only with this tag.
    assert created["tags"] == {"Application": "VideoUnderstandingSolution"}
    bedrock.create_prompt_version.assert_called_once_with(promptIdentifier="PROMPT123", description="Default version")
    put = ssm.put_parameter.call_args.kwargs
    assert put["Overwrite"] is True and put["Name"] == "vus-config"
    assert json.loads(put["Value"]) == {
        "label_detection_enabled": "1",
        "visual_extraction_prompt": {"prompt_id": "PROMPT123", "variant_name": "claude3", "version_id": "1"},
    }


def test_prompt_update_changes_the_existing_prompt_and_keeps_the_physical_id(prompt_env):
    """The prompt name is fixed, so a second create_prompt would fail with ConflictException."""
    module, bedrock, ssm = prompt_env
    ssm.get_parameter.return_value = {"Parameter": {"Value": "{}"}}
    bedrock.update_prompt.return_value = {"id": "PROMPT123"}
    bedrock.create_prompt_version.return_value = {"version": "2"}

    old_props = {**PROMPT_PROPS, "visual_extraction_task_prompt_text": "b2xkIHRhc2s="}
    result = module.on_event(
        {"RequestType": "Update", "PhysicalResourceId": "PROMPT123|1", "ResourceProperties": PROMPT_PROPS,
         "OldResourceProperties": old_props}, None
    )

    bedrock.create_prompt.assert_not_called()
    updated = bedrock.update_prompt.call_args.kwargs
    assert updated["promptIdentifier"] == "PROMPT123"
    assert updated["name"] == PROMPT_PROPS["visual_extraction_prompt_name"]
    assert updated["variants"][0]["templateConfiguration"]["chat"]["system"][0]["text"] == 'System with "quotes" & {braces}'
    bedrock.create_prompt_version.assert_called_once_with(promptIdentifier="PROMPT123", description="Default version")
    # Same physical ID, so CloudFormation does not delete the prompt as a replaced resource.
    assert result == {"PhysicalResourceId": "PROMPT123|1", "Data": {"PromptId": "PROMPT123", "VersionId": "2"}}
    assert json.loads(ssm.put_parameter.call_args.kwargs["Value"])["visual_extraction_prompt"]["version_id"] == "2"


def test_prompt_update_keeps_the_prompt_when_its_definition_did_not_change(prompt_env):
    """An operator may have published a tuned version; a redeploy that does not change the prompt keeps it."""
    module, bedrock, ssm = prompt_env
    props = {**PROMPT_PROPS, "ServiceToken": "arn:new-provider"}
    # The configuration points at version 2 (published by an earlier update), not the 1 in the physical ID.
    ssm.get_parameter.return_value = {"Parameter": {"Value": json.dumps(
        {"visual_extraction_prompt": {"prompt_id": "PROMPT123", "variant_name": "claude3", "version_id": "2"}})}}

    result = module.on_event(
        {"RequestType": "Update", "PhysicalResourceId": "PROMPT123|1", "ResourceProperties": props,
         "OldResourceProperties": {**PROMPT_PROPS, "ServiceToken": "arn:old-provider"}}, None
    )

    assert result == {"PhysicalResourceId": "PROMPT123|1", "Data": {"PromptId": "PROMPT123", "VersionId": "2"}}
    bedrock.update_prompt.assert_not_called()
    bedrock.create_prompt_version.assert_not_called()
    ssm.put_parameter.assert_not_called()


@pytest.mark.parametrize("config", [None, {"visual_extraction_prompt": {"prompt_id": "OTHER", "version_id": "9"}}, {}])
def test_prompt_update_reports_the_physical_id_version_when_the_config_has_none(prompt_env, config):
    module, bedrock, ssm = prompt_env
    if config is None:
        ssm.get_parameter.side_effect = ssm.exceptions.ParameterNotFound()
    else:
        ssm.get_parameter.return_value = {"Parameter": {"Value": json.dumps(config)}}
    result = module.on_event(
        {"RequestType": "Update", "PhysicalResourceId": "PROMPT123|1", "ResourceProperties": PROMPT_PROPS,
         "OldResourceProperties": PROMPT_PROPS}, None
    )
    assert result["Data"] == {"PromptId": "PROMPT123", "VersionId": "1"}
    bedrock.update_prompt.assert_not_called()
    if config and config["visual_extraction_prompt"]["prompt_id"] == "OTHER":
        # Pointed at another prompt on purpose, so it is left alone.
        ssm.put_parameter.assert_not_called()
    else:
        # The configuration names no prompt, so it is pointed back at this resource's version.
        written = json.loads(ssm.put_parameter.call_args.kwargs["Value"])
        assert written["visual_extraction_prompt"] == {"prompt_id": "PROMPT123", "variant_name": "claude3", "version_id": "1"}


def test_prompt_update_restores_the_prompt_after_cloudformation_rewrites_the_configuration(prompt_env):
    """A changed default configuration makes CloudFormation rewrite the parameter with empty prompt IDs."""
    module, bedrock, ssm = prompt_env
    defaults = {"label_detection_enabled": "1", "transcription_enabled": "0",
                "visual_extraction_prompt": {"prompt_id": "", "variant_name": "", "version_id": ""}}
    ssm.get_parameter.return_value = {"Parameter": {"Value": json.dumps(defaults)}}
    props = {**PROMPT_PROPS, "configuration_default_value": json.dumps(defaults)}
    module.on_event(
        {"RequestType": "Update", "PhysicalResourceId": "PROMPT123|2", "ResourceProperties": props,
         "OldResourceProperties": {**PROMPT_PROPS, "configuration_default_value": "{}"}}, None
    )
    bedrock.create_prompt_version.assert_not_called()
    written = json.loads(ssm.put_parameter.call_args.kwargs["Value"])
    assert written == {**defaults, "visual_extraction_prompt": {"prompt_id": "PROMPT123", "variant_name": "claude3", "version_id": "2"}}


def test_prompt_restore_uses_the_newest_version_not_the_one_in_the_physical_id(prompt_env):
    """Later updates publish new versions but keep the physical ID, which still names version 1."""
    module, bedrock, ssm = prompt_env
    ssm.get_parameter.return_value = {"Parameter": {"Value": json.dumps({"visual_extraction_prompt": {"prompt_id": ""}})}}
    bedrock.get_paginator.return_value.paginate.return_value = [
        {"promptSummaries": [{"version": "DRAFT"}, {"version": "1"}, {"version": "10"}]},
        {"promptSummaries": [{"version": "9"}]},
    ]
    result = module.on_event(
        {"RequestType": "Update", "PhysicalResourceId": "PROMPT123|1", "ResourceProperties": PROMPT_PROPS,
         "OldResourceProperties": PROMPT_PROPS}, None
    )
    bedrock.get_paginator.assert_called_once_with("list_prompts")
    bedrock.get_paginator.return_value.paginate.assert_called_once_with(promptIdentifier="PROMPT123")
    assert json.loads(ssm.put_parameter.call_args.kwargs["Value"])["visual_extraction_prompt"]["version_id"] == "10"
    assert result["Data"] == {"PromptId": "PROMPT123", "VersionId": "10"}


@pytest.mark.parametrize("versions, in_use, deleted", [
    (["DRAFT", "3", "10", "2", "4"], "2", "3"),
    (["DRAFT", "2", "5"], "5", "2"),
])
def test_prompt_update_makes_room_when_the_prompt_has_too_many_versions(prompt_env, versions, in_use, deleted):
    """Each change to the default prompt adds a version, and a prompt holds a limited number of them."""
    module, bedrock, ssm = prompt_env
    ssm.get_parameter.return_value = {"Parameter": {"Value": json.dumps(
        {"visual_extraction_prompt": {"prompt_id": "PROMPT123", "variant_name": "claude3", "version_id": in_use}})}}
    bedrock.get_paginator.return_value.paginate.return_value = [
        {"promptSummaries": [{"version": v, "description": "Default version"} for v in versions]}]
    quota = bedrock.exceptions.ServiceQuotaExceededException("too many versions")
    bedrock.update_prompt.return_value = {"id": "PROMPT123"}
    bedrock.create_prompt_version.side_effect = [quota, {"version": "11"}]
    old = dict(PROMPT_PROPS, visual_extraction_task_prompt_text=b64("old"))

    result = module.on_event({"RequestType": "Update", "PhysicalResourceId": "PROMPT123|1",
                              "ResourceProperties": PROMPT_PROPS, "OldResourceProperties": old}, None)

    bedrock.delete_prompt.assert_called_once_with(promptIdentifier="PROMPT123", promptVersion=deleted)
    assert bedrock.create_prompt_version.call_count == 2
    assert result["Data"]["VersionId"] == "11"


def test_prompt_update_leaves_a_configuration_that_names_another_prompt(prompt_env):
    """An operator who points the configuration at their own prompt keeps it when the default prompt changes."""
    module, bedrock, ssm = prompt_env
    ssm.get_parameter.return_value = {"Parameter": {"Value": json.dumps(
        {"visual_extraction_prompt": {"prompt_id": "OTHER", "variant_name": "mine", "version_id": "3"}})}}
    bedrock.get_paginator.return_value.paginate.return_value = [
        {"promptSummaries": [{"version": v, "description": "Default version"} for v in ["DRAFT", "3", "4"]]}]
    bedrock.update_prompt.return_value = {"id": "PROMPT123"}
    bedrock.create_prompt_version.side_effect = [bedrock.exceptions.ServiceQuotaExceededException("full"), {"version": "5"}]
    old = dict(PROMPT_PROPS, visual_extraction_task_prompt_text=b64("old"))

    result = module.on_event({"RequestType": "Update", "PhysicalResourceId": "PROMPT123|1",
                              "ResourceProperties": PROMPT_PROPS, "OldResourceProperties": old}, None)

    assert result["Data"] == {"PromptId": "PROMPT123", "VersionId": "5"}
    ssm.put_parameter.assert_not_called()
    # Version 3 of this prompt is not the one in use (that is OTHER's version 3), so it can go.
    bedrock.delete_prompt.assert_called_once_with(promptIdentifier="PROMPT123", promptVersion="3")


def test_making_room_never_deletes_the_operator_version_in_use(prompt_env):
    module, bedrock, ssm = prompt_env
    ssm.get_parameter.return_value = {"Parameter": {"Value": json.dumps(
        {"visual_extraction_prompt": {"prompt_id": "PROMPT123", "variant_name": "claude3", "version_id": "2"}})}}
    bedrock.get_prompt.return_value = {"version": "2", "description": "my tuned prompt"}
    bedrock.get_paginator.return_value.paginate.return_value = [
        {"promptSummaries": [{"version": v, "description": "Default version"} for v in ["DRAFT", "2", "3", "4"]]}]
    bedrock.update_prompt.return_value = {"id": "PROMPT123"}
    bedrock.create_prompt_version.side_effect = [bedrock.exceptions.ServiceQuotaExceededException("full"), {"version": "5"}]
    old = dict(PROMPT_PROPS, visual_extraction_task_prompt_text=b64("old"))

    module.on_event({"RequestType": "Update", "PhysicalResourceId": "PROMPT123|1",
                     "ResourceProperties": PROMPT_PROPS, "OldResourceProperties": old}, None)

    bedrock.delete_prompt.assert_called_once_with(promptIdentifier="PROMPT123", promptVersion="3")
    ssm.put_parameter.assert_not_called()


def test_changing_the_version_description_still_recognises_the_stacks_own_versions(prompt_env):
    """The description is a prompt property, so the update that changes it sees older versions with the old one."""
    module, bedrock, ssm = prompt_env
    ssm.get_parameter.return_value = {"Parameter": {"Value": json.dumps(
        {"visual_extraction_prompt": {"prompt_id": "PROMPT123", "variant_name": "claude3", "version_id": "4"}})}}
    bedrock.get_prompt.return_value = {"version": "4", "description": "Default version"}
    bedrock.update_prompt.return_value = {"id": "PROMPT123"}
    bedrock.create_prompt_version.return_value = {"version": "5"}
    props = dict(PROMPT_PROPS, visual_extraction_prompt_version_description="Release 2 prompt")

    module.on_event({"RequestType": "Update", "PhysicalResourceId": "PROMPT123|1",
                     "ResourceProperties": props, "OldResourceProperties": PROMPT_PROPS}, None)

    assert json.loads(ssm.put_parameter.call_args.kwargs["Value"])["visual_extraction_prompt"]["version_id"] == "5"


@pytest.mark.parametrize("description, rewritten", [
    ("Default version", True),            # published by this stack: follow the new default prompt
    ("my tuned prompt", False),           # published by the operator: keep it in use
])
def test_prompt_update_keeps_a_version_the_operator_published(prompt_env, description, rewritten):
    module, bedrock, ssm = prompt_env
    ssm.get_parameter.return_value = {"Parameter": {"Value": json.dumps(
        {"visual_extraction_prompt": {"prompt_id": "PROMPT123", "variant_name": "claude3", "version_id": "4"}})}}
    bedrock.update_prompt.return_value = {"id": "PROMPT123"}
    bedrock.create_prompt_version.return_value = {"version": "5"}
    bedrock.get_prompt.return_value = {"version": "4", "description": description}
    old = dict(PROMPT_PROPS, visual_extraction_task_prompt_text=b64("old"))

    module.on_event({"RequestType": "Update", "PhysicalResourceId": "PROMPT123|1",
                     "ResourceProperties": PROMPT_PROPS, "OldResourceProperties": old}, None)

    bedrock.get_prompt.assert_called_once_with(promptIdentifier="PROMPT123", promptVersion="4")
    assert ssm.put_parameter.called is rewritten


def test_prompt_update_rewrites_the_configuration_when_its_version_is_gone(prompt_env):
    module, bedrock, ssm = prompt_env
    bedrock.exceptions.ResourceNotFoundException = type("ResourceNotFoundException", (Exception,), {})
    ssm.get_parameter.return_value = {"Parameter": {"Value": json.dumps(
        {"visual_extraction_prompt": {"prompt_id": "PROMPT123", "variant_name": "claude3", "version_id": "4"}})}}
    bedrock.update_prompt.return_value = {"id": "PROMPT123"}
    bedrock.create_prompt_version.return_value = {"version": "5"}
    bedrock.get_prompt.side_effect = bedrock.exceptions.ResourceNotFoundException("deleted")
    old = dict(PROMPT_PROPS, visual_extraction_task_prompt_text=b64("old"))

    module.on_event({"RequestType": "Update", "PhysicalResourceId": "PROMPT123|1",
                     "ResourceProperties": PROMPT_PROPS, "OldResourceProperties": old}, None)

    assert json.loads(ssm.put_parameter.call_args.kwargs["Value"])["visual_extraction_prompt"]["version_id"] == "5"


def test_prompt_update_still_fails_when_no_old_version_can_go(prompt_env):
    module, bedrock, ssm = prompt_env
    ssm.get_parameter.return_value = {"Parameter": {"Value": json.dumps(
        {"visual_extraction_prompt": {"prompt_id": "PROMPT123", "variant_name": "claude3", "version_id": "1"}})}}
    bedrock.get_paginator.return_value.paginate.return_value = [{"promptSummaries": [{"version": "DRAFT"}, {"version": "1"}]}]
    quota = bedrock.exceptions.ServiceQuotaExceededException("too many versions")
    bedrock.update_prompt.return_value = {"id": "PROMPT123"}
    bedrock.create_prompt_version.side_effect = quota
    old = dict(PROMPT_PROPS, visual_extraction_task_prompt_text=b64("old"))

    with pytest.raises(bedrock.exceptions.ServiceQuotaExceededException):
        module.on_event({"RequestType": "Update", "PhysicalResourceId": "PROMPT123|1",
                         "ResourceProperties": PROMPT_PROPS, "OldResourceProperties": old}, None)
    bedrock.delete_prompt.assert_not_called()


def test_making_room_skips_versions_someone_else_published(prompt_env):
    """Only the stack's own versions are cleaned up; an operator's older version stays."""
    module, bedrock, ssm = prompt_env
    ssm.get_parameter.return_value = {"Parameter": {"Value": json.dumps(
        {"visual_extraction_prompt": {"prompt_id": "PROMPT123", "variant_name": "claude3", "version_id": "5"}})}}
    bedrock.get_paginator.return_value.paginate.return_value = [{"promptSummaries": [
        {"version": "DRAFT", "description": "prompt"},
        {"version": "2", "description": "my experiment"},
        {"version": "3", "description": "Default version"},
        {"version": "5", "description": "Default version"},
    ]}]
    bedrock.update_prompt.return_value = {"id": "PROMPT123"}
    bedrock.create_prompt_version.side_effect = [bedrock.exceptions.ServiceQuotaExceededException("full"), {"version": "6"}]
    old = dict(PROMPT_PROPS, visual_extraction_task_prompt_text=b64("old"))

    module.on_event({"RequestType": "Update", "PhysicalResourceId": "PROMPT123|1",
                     "ResourceProperties": PROMPT_PROPS, "OldResourceProperties": old}, None)

    bedrock.delete_prompt.assert_called_once_with(promptIdentifier="PROMPT123", promptVersion="3")


def test_prompt_create_starts_config_when_parameter_missing(prompt_env):
    module, _, ssm = prompt_env
    ssm.get_parameter.side_effect = ssm.exceptions.ParameterNotFound()

    module.on_event({"RequestType": "Create", "ResourceProperties": PROMPT_PROPS}, None)

    assert list(json.loads(ssm.put_parameter.call_args.kwargs["Value"])) == ["visual_extraction_prompt"]


def test_prompt_delete_removes_prompt(prompt_env):
    module, bedrock, _ = prompt_env
    result = module.on_event({"RequestType": "Delete", "PhysicalResourceId": "PROMPT123|1"}, None)
    assert result == {"PhysicalResourceId": "PROMPT123|1"}
    bedrock.delete_prompt.assert_called_once_with(promptIdentifier="PROMPT123")


def test_prompt_delete_ignores_already_deleted_prompt(prompt_env):
    module, bedrock, _ = prompt_env
    bedrock.delete_prompt.side_effect = RuntimeError("ResourceNotFound")
    assert module.on_event({"RequestType": "Delete", "PhysicalResourceId": "P|2"}, None) == {"PhysicalResourceId": "P|2"}


def test_prompt_invalid_request_type(prompt_env):
    module, _, _ = prompt_env
    with pytest.raises(Exception, match="Invalid request type: x"):
        module.on_event({"RequestType": "X"}, None)


# ----------------------------------------------------------- amplify_deploy_lambda


def pipeline_event(params):
    return {
        "CodePipeline.job": {
            "id": "job-1",
            "data": {"actionConfiguration": {"configuration": {"UserParameters": json.dumps(params)}}},
        }
    }


@pytest.fixture
def amplify_mod():
    return load_module("amplify_deploy_lambda/index.py", {"AMPLIFY_APP_ID": "app-1", "BRANCH_NAME": "main"})


def test_amplify_starts_bucket_prefix_deployment_and_reports_success(amplify_mod):
    result = amplify_mod.handler(pipeline_event({"bucket_name": "ui-bucket", "prefix": "build/123"}), None)

    assert result["statusCode"] == 200
    amplify_mod.amplify.start_deployment.assert_called_once_with(
        appId="app-1", branchName="main", sourceUrl="s3://ui-bucket/build/123/", sourceUrlType="BUCKET_PREFIX"
    )
    amplify_mod.codepipeline.put_job_success_result.assert_called_once_with(jobId="job-1")
    amplify_mod.codepipeline.put_job_failure_result.assert_not_called()


def test_amplify_failure_reports_job_failure_and_reraises(amplify_mod):
    amplify_mod.amplify.start_deployment.side_effect = RuntimeError("app not found")

    with pytest.raises(RuntimeError, match="app not found"):
        amplify_mod.handler(pipeline_event({"bucket_name": "b", "prefix": "p"}), None)

    failure = amplify_mod.codepipeline.put_job_failure_result.call_args.kwargs
    assert failure["jobId"] == "job-1"
    assert failure["failureDetails"] == {"message": json.dumps("app not found"), "type": "JobFailed"}


def test_amplify_bad_user_parameters_reports_job_failure(amplify_mod):
    with pytest.raises(KeyError):
        amplify_mod.handler(pipeline_event({"bucket_name": "b"}), None)
    amplify_mod.codepipeline.put_job_failure_result.assert_called_once()
