# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Synth tests for the CDK app and stack (no AWS calls, no Docker bundling)."""
import json
import os
import runpy
import sys
from unittest import mock

import pytest

from tests.conftest import REPO_ROOT

os.environ.setdefault("JSII_RUNTIME_PACKAGE_CACHE", "disabled")

from aws_cdk import App, Environment  # noqa: E402
from aws_cdk.assertions import Annotations, Match, Template  # noqa: E402

NO_BUNDLING = {"aws:cdk:bundling-stacks": [], "email": "admin@example.com"}


@pytest.fixture(scope="module")
def ui_zip():
    """The stack ships webui/ui_repo*.zip (made by utils/deploy.sh); create a placeholder if missing."""
    webui = REPO_ROOT / "webui"
    existing = list(webui.glob("ui_repo*.zip"))
    created = None
    if not existing:
        created = webui / "ui_repo_test.zip"
        created.write_bytes(b"PK\x05\x06" + b"\x00" * 18)  # empty zip archive
    yield
    if created:
        created.unlink()


@pytest.fixture(scope="module")
def synth(ui_zip):
    cwd = os.getcwd()
    os.chdir(REPO_ROOT)
    sys.path.insert(0, str(REPO_ROOT / "lib"))
    try:
        from video_understanding_solution_stack import VideoUnderstandingSolutionStack

        app = App(context=NO_BUNDLING)
        stack = VideoUnderstandingSolutionStack(
            app, "VideoUnderstandingStack", env=Environment(account="123456789012", region="us-west-2")
        )
        template = Template.from_stack(stack)
        yield stack, template
    finally:
        sys.path.remove(str(REPO_ROOT / "lib"))
        os.chdir(cwd)


def resources(template, type_):
    return template.find_resources(type_)


def env_vars_of_codebuild(template):
    (project,) = resources(template, "AWS::CodeBuild::Project").values()
    return {e["Name"]: e["Value"] for e in project["Properties"]["Environment"]["EnvironmentVariables"]}


def test_cdk_nag_has_no_unsuppressed_errors(synth):
    stack, _ = synth
    errors = Annotations.from_stack(stack).find_error("*", Match.string_like_regexp("AwsSolutions-.*"))
    assert errors == [], [e.entry.data for e in errors]


def test_core_resources_exist(synth):
    _, t = synth
    t.resource_count_is("AWS::EC2::VPC", 1)
    t.resource_count_is("AWS::EC2::NatGateway", 1)
    t.resource_count_is("AWS::StepFunctions::StateMachine", 1)
    t.resource_count_is("AWS::ECS::Cluster", 1)
    t.resource_count_is("AWS::RDS::DBCluster", 1)
    t.resource_count_is("AWS::Cognito::UserPool", 1)
    t.resource_count_is("AWS::Cognito::IdentityPool", 1)
    t.resource_count_is("AWS::ApiGateway::RestApi", 1)
    t.resource_count_is("AWS::Amplify::App", 1)
    t.resource_count_is("AWS::CodePipeline::Pipeline", 1)


def test_video_bucket_is_private_and_triggers_eventbridge(synth):
    _, t = synth
    t.has_resource_properties(
        "AWS::S3::Bucket",
        {
            "PublicAccessBlockConfiguration": {
                "BlockPublicAcls": True,
                "BlockPublicPolicy": True,
                "IgnorePublicAcls": True,
                "RestrictPublicBuckets": True,
            },
            "LoggingConfiguration": Match.object_like({"LogFilePrefix": "access_logs/"}),
        },
    )
    t.has_resource_properties(
        "AWS::Events::Rule",
        {
            "EventPattern": Match.object_like(
                {
                    "source": ["aws.s3"],
                    "detail-type": ["Object Created"],
                    "detail": Match.object_like({"object": {"key": [{"wildcard": "source/*"}]}}),
                }
            )
        },
    )


def test_user_pool_enforces_mfa_and_admin_only_signup(synth):
    _, t = synth
    t.has_resource_properties(
        "AWS::Cognito::UserPool",
        {
            "MfaConfiguration": "ON",
            "EnabledMfas": ["SOFTWARE_TOKEN_MFA"],
            "AdminCreateUserConfig": Match.object_like({"AllowAdminCreateUserOnly": True}),
            "Policies": {"PasswordPolicy": Match.object_like({"MinimumLength": 12, "RequireSymbols": True})},
        },
    )
    t.has_resource_properties("AWS::Cognito::IdentityPool", {"AllowUnauthenticatedIdentities": False})


def test_database_is_encrypted_in_isolated_subnets_with_rotation(synth):
    _, t = synth
    t.has_resource_properties(
        "AWS::RDS::DBCluster",
        {"Engine": "aurora-postgresql", "StorageEncrypted": True, "DeletionProtection": Match.any_value()},
    )
    assert resources(t, "AWS::SecretsManager::RotationSchedule")


def test_analyzer_task_gets_model_and_folder_configuration(synth):
    _, t = synth
    (sfn,) = resources(t, "AWS::StepFunctions::StateMachine").values()
    definition = str(sfn["Properties"]["DefinitionString"])
    for name in ("MODEL_ID", "VQA_MODEL_ID", "EMBEDDING_MODEL_ID", "FRAME_INTERVAL", "VIDEO_S3_PATH", "TRANSCRIPTION_JOB_NAME"):
        assert name in definition


def test_ui_build_substitutes_values_containing_slashes(synth):
    """Folder names and the API URL contain '/', so sed must not use '/' as its delimiter."""
    _, t = synth
    env = env_vars_of_codebuild(t)
    assert env["TRANSCRIPTION_FOLDER"] == "audio_transcript/source"
    assert "Fn::Join" in str(env["REST_API_URL"])  # resolved at deploy time, passed through unescaped
    (project,) = resources(t, "AWS::CodeBuild::Project").values()
    buildspec = project["Properties"]["Source"]["BuildSpec"]
    seds = [line for line in buildspec.splitlines() if "sed -i" in line]
    assert len(seds) == 16
    assert all('s|PLACEHOLDER_' in line and '|g' in line for line in seds), seds
    assert not any("s/PLACEHOLDER_" in line for line in seds)


def test_ui_build_pins_node_20(synth):
    """The npm overrides need Node 20, which STANDARD_7_0 does not use by default."""
    _, t = synth
    (project,) = resources(t, "AWS::CodeBuild::Project").values()
    buildspec = json.loads(project["Properties"]["Source"]["BuildSpec"])
    assert buildspec["phases"]["install"] == {"runtime-versions": {"nodejs": "20"}}
    assert list(buildspec["phases"]) == ["install", "pre_build", "build"]


def test_user_pool_declares_the_invite_message_with_the_portal_url(synth):
    """CloudFormation writes AdminCreateUserConfig on every pool update, so the message must be in the template."""
    _, t = synth
    (pool,) = resources(t, "AWS::Cognito::UserPool").values()
    config = pool["Properties"]["AdminCreateUserConfig"]
    assert config["AllowAdminCreateUserOnly"] is True
    template = config["InviteMessageTemplate"]
    assert template["EmailSubject"] == "Welcome to the video understanding solution"
    for message in (template["EmailMessage"], template["SMSMessage"]):
        text = json.dumps(message)
        assert "{username}" in text and "{####}" in text
        assert "https://main." in text and "VideoUnderstandingSolutionUIApp" in text and "DefaultDomain" in text
    (setup,) = resources(t, "Custom::CognitoAdminUser").values()
    domain = setup["Properties"]["url"]["Fn::Join"][1][1]  # ["https://main.", <Amplify DefaultDomain>]
    assert setup["Properties"]["url"]["Fn::Join"][1][0] == "https://main."
    assert domain in template["EmailMessage"]["Fn::Join"][1] and domain in template["SMSMessage"]["Fn::Join"][1]


def test_user_pool_uses_threat_protection_feature_plan(synth):
    _, t = synth
    t.has_resource_properties(
        "AWS::Cognito::UserPool",
        {"UserPoolTier": "PLUS", "UserPoolAddOns": {"AdvancedSecurityMode": "ENFORCED"}},
    )


def test_prompt_setup_runs_again_when_the_default_configuration_changes(synth):
    """CloudFormation rewrites the parameter when its default changes, so the prompt setup must get an Update."""
    _, t = synth
    [prompt_setup] = [r for k, r in resources(t, "AWS::CloudFormation::CustomResource").items() if k.startswith("PromptSetup")]
    [parameter] = [k for k in resources(t, "AWS::SSM::Parameter") if "configuration" in k.lower()]
    assert prompt_setup["Properties"]["configuration_default_value"] == {"Fn::GetAtt": [parameter, "Value"]}


def test_prompt_setup_can_only_change_prompts_of_its_account_and_region(synth):
    _, t = synth
    [role] = [r for r in resources(t, "AWS::IAM::Role").values() if "prompt-setup" in str(r["Properties"].get("RoleName"))]
    statements = [s for p in role["Properties"]["Policies"] for s in p["PolicyDocument"]["Statement"]]
    by_action = {}
    for s in statements:
        for action in [s["Action"]] if isinstance(s["Action"], str) else s["Action"]:
            by_action[action] = s["Resource"]
    assert by_action["bedrock:CreatePrompt"] == "*"  # no resource-level permission for create
    for action in ("bedrock:DeletePrompt", "bedrock:CreatePromptVersion", "bedrock:ListPrompts", "bedrock:GetPrompt",
                   "bedrock:TagResource"):
        assert by_action[action] != "*"
        assert "prompt/*" in json.dumps(by_action[action])
    # Creating is allowed only with the solution's tag, and tagging only with that tag.
    tag_conditions = {"aws:RequestTag/Application": "VideoUnderstandingSolution"}
    for s in statements:
        if set(_actions(s)) & {"bedrock:CreatePrompt", "bedrock:TagResource"}:
            assert tag_conditions.items() <= s["Condition"]["StringEquals"].items(), s
            assert s["Condition"]["ForAllValues:StringEquals"] == {"aws:TagKeys": ["Application"]}, s


def _statements_of_role(t, name_suffix):
    """Inline policy statements of the role whose name ends with name_suffix."""
    [role] = [r for r in resources(t, "AWS::IAM::Role").values() if str(r["Properties"].get("RoleName", "")).endswith(name_suffix)]
    return [s for p in role["Properties"].get("Policies", []) for s in p["PolicyDocument"]["Statement"]]


def _actions(statement):
    return [statement["Action"]] if isinstance(statement["Action"], str) else statement["Action"]


# Actions with no resource-level permissions (Service Authorization Reference), so "*" is required.
NO_RESOURCE_LEVEL = {
    "ecr:GetAuthorizationToken", "rekognition:GetLabelDetection",
    "rekognition:RecognizeCelebrities", "rekognition:DetectFaces",
}


def test_analyzer_gets_only_the_rekognition_actions_it_calls(synth):
    """The analyzer reads label detection results and calls RecognizeCelebrities and DetectFaces, nothing else."""
    _, t = synth
    granted = {a for s in _statements_of_role(t, "-main-analyzer") if s["Effect"] == "Allow"
               for a in _actions(s) if a.startswith("rekognition:")}
    assert granted == {"rekognition:GetLabelDetection", "rekognition:RecognizeCelebrities", "rekognition:DetectFaces"}


def test_analyzer_roles_use_wildcard_resources_only_where_required(synth):
    _, t = synth
    for role in ("-main-analyzer-execution", "-main-analyzer"):
        for s in _statements_of_role(t, role):
            if s["Resource"] == "*":
                assert set(_actions(s)) <= NO_RESOURCE_LEVEL, _actions(s)
    execution = _statements_of_role(t, "main-analyzer-execution")
    logs = [s for s in execution if "logs:PutLogEvents" in _actions(s)][0]
    assert "-analyzer:*" in json.dumps(logs["Resource"])
    analyzer = [s for s in _statements_of_role(t, "main-analyzer") if "bedrock:GetPrompt" in _actions(s)]
    assert analyzer and all("prompt/*" in json.dumps(s["Resource"]) for s in analyzer)


def test_state_machine_can_start_transcription_jobs_only_in_this_account_and_region(synth):
    _, t = synth
    statements = [
        s for k, p in resources(t, "AWS::IAM::Policy").items() if k.startswith("StartVideoAnalysisSfnRole")
        for s in p["Properties"]["PolicyDocument"]["Statement"]
    ]
    transcribe = [s for s in statements if "transcribe:startTranscriptionJob" in _actions(s)]
    assert [s["Resource"] for s in transcribe] == ["arn:aws:transcribe:us-west-2:123456789012:transcription-job/*"]


def test_state_machine_calls_rekognition_only_in_the_deployment_region(synth):
    _, t = synth
    statements = [
        s for k, p in resources(t, "AWS::IAM::Policy").items() if k.startswith("StartVideoAnalysisSfnRole")
        for s in p["Properties"]["PolicyDocument"]["Statement"]
    ]
    [deny] = [s for s in statements if s["Effect"] == "Deny"]
    assert set(_actions(deny)) == {"rekognition:StartLabelDetection", "rekognition:GetLabelDetection"}
    assert deny["Resource"] == "*"
    assert deny["Condition"] == {"StringNotEquals": {"aws:RequestedRegion": "us-west-2"}}
    allowed = {a.lower() for s in statements if s["Effect"] == "Allow" for a in _actions(s) if a.startswith("rekognition")}
    assert allowed == {a.lower() for a in _actions(deny)}  # the deny covers every Rekognition action allowed


def _definition(t):
    """The state machine definition as a dict, with the CloudFormation tokens left as placeholders."""
    (sfn,) = resources(t, "AWS::StepFunctions::StateMachine").values()
    parts = sfn["Properties"]["DefinitionString"]["Fn::Join"][1]
    return json.loads("".join(p if isinstance(p, str) else "TOKEN" for p in parts))


def test_unsupported_files_end_in_a_fail_state_before_analysis(synth):
    """Preprocessing answers 400 for files other than .mp4 and .mov; the pipeline must stop there."""
    _, t = synth
    states = _definition(t)["States"]
    [preprocessing] = [name for name, s in states.items() if s.get("Next") == "SupportedVideoChoice"]
    choice = states["SupportedVideoChoice"]
    assert choice["Type"] == "Choice"
    assert choice["Choices"] == [
        {"Variable": "$.preprocessingResult.Payload.statusCode", "NumericEquals": 400, "Next": "Unsupported video file"}
    ]
    assert states[choice["Default"]]["Type"] == "Parallel"
    assert states["Unsupported video file"] == {
        "Type": "Fail", "Error": "UnsupportedVideoFile", "Cause": "Only .mp4 and .mov videos are analyzed."
    }
    assert states[preprocessing]["ResultPath"] == "$.preprocessingResult"


def test_preprocessing_and_search_are_called_through_their_provisioned_aliases(synth):
    """The provisioned concurrency sits on the aliases, so the callers must invoke the aliases, not $LATEST."""
    _, t = synth
    aliases = {k: a for k, a in resources(t, "AWS::Lambda::Alias").items()}
    preprocessing_alias = next(k for k in aliases if k.startswith("PreprocessingLambdaAlias"))
    search_alias = next(k for k in aliases if k.startswith("VideoSearchLambdaAlias"))
    assert all("ProvisionedConcurrencyConfig" not in a["Properties"] for a in aliases.values())  # set by auto scaling
    (sfn,) = resources(t, "AWS::StepFunctions::StateMachine").values()
    assert {"Ref": preprocessing_alias} in sfn["Properties"]["DefinitionString"]["Fn::Join"][1]
    uris = [json.dumps(m["Properties"]["Integration"].get("Uri")) for m in resources(t, "AWS::ApiGateway::Method").values()
            if m["Properties"].get("Integration", {}).get("Type") == "AWS_PROXY"]
    assert uris and all(json.dumps({"Ref": search_alias}) in u for u in uris)


def test_analyzer_task_runs_without_a_public_ip(synth):
    _, t = synth
    (sfn,) = resources(t, "AWS::StepFunctions::StateMachine").values()
    definition = json.dumps(sfn["Properties"]["DefinitionString"])
    assert "awsvpcConfiguration" in definition.lower() or "NetworkConfiguration" in definition
    # CDK leaves AssignPublicIp out when it is off, and ECS then defaults to DISABLED.
    assert "AssignPublicIp" not in definition


def test_analyzer_image_token_is_granted_once(synth):
    _, t = synth
    statements = [s for s in _statements_of_role(t, "main-analyzer-execution")] + [
        s for k, p in resources(t, "AWS::IAM::Policy").items() if k.startswith("AnalyzerExecutionRole")
        for s in p["Properties"]["PolicyDocument"]["Statement"]
    ]
    assert len([s for s in statements if "ecr:GetAuthorizationToken" in _actions(s)]) == 1


def test_wildcard_resources_are_limited_to_the_deployment_region(synth):
    """Actions with no resource-level permissions must use "*", so they are pinned to the region instead."""
    _, t = synth
    wildcard = [
        s for r in resources(t, "AWS::IAM::Role").values() for p in r["Properties"].get("Policies", [])
        for s in p["PolicyDocument"]["Statement"]
        if s["Resource"] == "*" and set(_actions(s)) & {"bedrock:CreatePrompt", "rekognition:DetectFaces"}
    ]
    assert len(wildcard) == 2
    for s in wildcard:
        assert s["Condition"]["StringEquals"]["aws:RequestedRegion"] == "us-west-2", s


def test_ui_deploy_function_reports_job_results_only_in_the_deployment_region(synth):
    """The pipeline's Lambda action grants the job result actions on "*", so a Deny pins the region."""
    _, t = synth
    [role] = [r for r in resources(t, "AWS::IAM::Role").values()
              if any(p["PolicyName"] == "CallCodePipeline" for p in r["Properties"].get("Policies", []))]
    [deny] = [s for p in role["Properties"]["Policies"] if p["PolicyName"] == "CallCodePipeline" for s in p["PolicyDocument"]["Statement"]]
    assert deny["Effect"] == "Deny" and deny["Resource"] == "*"
    assert deny["Condition"] == {"StringNotEquals": {"aws:RequestedRegion": "us-west-2"}}
    granted = {
        a for k, p in resources(t, "AWS::IAM::Policy").items() if k.startswith("AmplifyDeployRole")
        for s in p["Properties"]["PolicyDocument"]["Statement"] if s["Effect"] == "Allow" for a in _actions(s)
    }
    assert granted == set(_actions(deny)) == {"codepipeline:PutJobSuccessResult", "codepipeline:PutJobFailureResult"}


def test_model_invocation_is_limited_to_the_models_the_solution_uses(synth):
    _, t = synth
    statements = [
        s for r in resources(t, "AWS::IAM::Role").values() for p in r["Properties"].get("Policies", [])
        for s in p["PolicyDocument"]["Statement"]
    ] + [s for p in resources(t, "AWS::IAM::Policy").values() for s in p["Properties"]["PolicyDocument"]["Statement"]]
    invoke = [s for s in statements if "bedrock:InvokeModel" in _actions(s)]
    # The search Lambda, the analyzer and the web UI users each get two statements.
    assert len(invoke) == 6
    profiles = [
        "arn:aws:bedrock:us-west-2:123456789012:inference-profile/us.anthropic.claude-haiku-5-5",
        "arn:aws:bedrock:us-west-2:123456789012:inference-profile/us.anthropic.claude-sonnet-5-5",
    ]
    # A "us." profile can route to any US region, including one AWS adds to it later.
    models = [
        f"arn:aws:bedrock:{region}::foundation-model/anthropic.claude-{size}-5-5"
        for size in ("haiku", "sonnet") for region in ("us-east-1", "us-east-2", "us-west-1", "us-west-2")
    ]
    for s in invoke:
        assert "*" not in json.dumps(s["Resource"]), s
        if "Condition" in s:
            # The Claude models, in the US regions and only through those profiles.
            assert s["Resource"] == models, s
            assert s["Condition"] == {"StringEquals": {"bedrock:InferenceProfileArn": profiles}}, s
        else:
            assert s["Resource"] == ["arn:aws:bedrock:us-west-2::foundation-model/cohere.embed-multilingual-v3", *profiles], s


def test_analyzer_can_pull_only_its_own_image_repository(synth):
    _, t = synth
    pulls = [
        s for k, p in resources(t, "AWS::IAM::Policy").items() if k.startswith("AnalyzerExecutionRole")
        for s in p["Properties"]["PolicyDocument"]["Statement"] if "ecr:BatchGetImage" in _actions(s)
    ]
    pulls += [s for s in _statements_of_role(t, "main-analyzer-execution") if "ecr:BatchGetImage" in _actions(s)]
    assert len(pulls) == 1
    resource = json.dumps(pulls[0]["Resource"])
    assert "repository/cdk-" in resource and "container-assets" in resource and "repository/*" not in resource


def test_amplify_can_only_read_the_ui_artifacts_bucket(synth):
    _, t = synth
    amplify = [
        s for p in resources(t, "AWS::S3::BucketPolicy").values() for s in p["Properties"]["PolicyDocument"]["Statement"]
        if s.get("Principal") == {"Service": "amplify.amazonaws.com"}
    ]
    assert amplify
    for s in amplify:
        # A BUCKET_PREFIX deployment needs only these, and only an Amplify app in this account may use them.
        assert set(_actions(s)) == {"s3:GetObject", "s3:ListBucket"}, _actions(s)
        assert s["Condition"] == {"StringEquals": {"aws:SourceAccount": "123456789012"}}


def test_ui_deploy_function_cannot_write_to_the_artifacts_bucket(synth):
    _, t = synth
    [role] = [r for r in resources(t, "AWS::IAM::Role").values()
              if any(p["PolicyName"] == "AmplifyDeployAccessS3" for p in r["Properties"].get("Policies", []))]
    s3 = [s for p in role["Properties"]["Policies"] if p["PolicyName"] == "AmplifyDeployAccessS3" for s in p["PolicyDocument"]["Statement"]]
    assert {a for s in s3 for a in _actions(s)} == {"s3:GetObject", "s3:ListBucket"}


def test_web_ui_reads_objects_only_in_its_folders_and_lists_only_the_bucket(synth):
    _, t = synth
    [role] = [r for r in resources(t, "AWS::IAM::Role").values()
              if any(p["PolicyName"] == "WebUIPolicy" for p in r["Properties"].get("Policies", []))]
    statements = [s for p in role["Properties"]["Policies"] if p["PolicyName"] == "WebUIPolicy"
                  for s in p["PolicyDocument"]["Statement"]]
    by_action = {}
    for s in statements:
        for a in _actions(s):
            if a.startswith("s3:"):
                by_action.setdefault(a, []).extend(s["Resource"] if isinstance(s["Resource"], list) else [s["Resource"]])
    assert by_action["s3:ListBucket"] and all(not json.dumps(r).endswith('*"') for r in by_action["s3:ListBucket"])
    # Every GetObject resource is an object path inside one of the UI's folders, never the bucket itself.
    assert by_action["s3:GetObject"] and all(json.dumps(r).endswith('/*"]]}') or json.dumps(r).endswith('/*"')
                                             for r in by_action["s3:GetObject"]), by_action["s3:GetObject"]


def test_eventbridge_role_starts_the_analysis_state_machine(synth):
    _, t = synth
    [role] = [r for r in resources(t, "AWS::IAM::Role").values()
              if any(p["PolicyName"] == "EventBridgeTriggersStepFunctionPolicy" for p in r["Properties"].get("Policies", []))]
    [statement] = [s for p in role["Properties"]["Policies"] for s in p["PolicyDocument"]["Statement"]]
    assert statement["Action"] == "states:StartExecution"
    assert "Ref" in statement["Resource"]  # the state machine ARN, not a hand-built string


def test_lambdas_use_supported_python_runtime(synth):
    _, t = synth
    runtimes = {f["Properties"].get("Runtime") for f in resources(t, "AWS::Lambda::Function").values()}
    runtimes.discard(None)
    assert runtimes, "no Lambda functions found"
    for runtime in runtimes:
        assert runtime.startswith("python3.1") or runtime.startswith("nodejs"), runtime


# --------------------------------------------------------------------- app.py


def run_app(region, monkeypatch, ui_zip_fixture=None):
    monkeypatch.setenv("CDK_DEPLOY_ACCOUNT", "123456789012")
    monkeypatch.setenv("CDK_DEPLOY_REGION", region)
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.syspath_prepend(str(REPO_ROOT / "lib"))
    return runpy.run_path(str(REPO_ROOT / "lib" / "app.py"), run_name="__main__")


def test_app_rejects_unsupported_region(monkeypatch, capsys):
    with mock.patch("aws_cdk.App") as app_cls:
        with pytest.raises(SystemExit, match="Please use only one of these regions"):
            run_app("ap-southeast-1", monkeypatch)
    app_cls.assert_not_called()


def test_app_allows_an_unsupported_region_for_destroy(monkeypatch, capsys):
    """utils/destroy.sh sets VUS_DESTROY so a stack deployed elsewhere by an older version can be removed."""
    monkeypatch.setenv("VUS_DESTROY", "1")
    app = mock.MagicMock()
    stack_cls = mock.MagicMock()
    with mock.patch("aws_cdk.App", return_value=app), mock.patch("aws_cdk.Tags"), mock.patch.dict(
        sys.modules, {"video_understanding_solution_stack": mock.MagicMock(VideoUnderstandingSolutionStack=stack_cls)}
    ):
        run_app("eu-west-1", monkeypatch)
    assert "Please use only one of these regions" in capsys.readouterr().out
    app.synth.assert_called_once()


def test_destroy_script_sets_the_destroy_flag():
    script = (REPO_ROOT / "utils" / "destroy.sh").read_text()
    assert "export VUS_DESTROY=1" in script


def test_app_synthesizes_tagged_stack(monkeypatch, capsys, ui_zip):
    app = mock.MagicMock()
    stack_cls = mock.MagicMock()
    tags = mock.MagicMock()
    with mock.patch("aws_cdk.App", return_value=app), mock.patch("aws_cdk.Tags", tags), mock.patch(
        "video_understanding_solution_stack.VideoUnderstandingSolutionStack", stack_cls, create=True
    ):
        sys.modules.pop("video_understanding_solution_stack", None)
        fake_module = mock.MagicMock(VideoUnderstandingSolutionStack=stack_cls)
        with mock.patch.dict(sys.modules, {"video_understanding_solution_stack": fake_module}):
            run_app("us-west-2", monkeypatch)

    assert "Region: us-west-2" in capsys.readouterr().out
    assert stack_cls.call_args.args[1] == "VideoUnderstandingStack"
    tags.of.return_value.add.assert_called_once_with("Application", "VideoUnderstandingSolution")
    app.synth.assert_called_once()
