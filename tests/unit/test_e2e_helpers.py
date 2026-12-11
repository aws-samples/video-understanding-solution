# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for the live e2e helpers that change the deployed stack (no AWS calls)."""
from unittest import mock

import pytest

from tests.e2e import vus_e2e


@pytest.fixture
def idp(monkeypatch):
    client = mock.MagicMock(name="cognito-idp")
    monkeypatch.setattr(vus_e2e, "_session", lambda: mock.Mock(client=lambda name: client))
    return client


def test_create_test_user_deletes_the_user_when_mfa_setup_fails(idp, monkeypatch):
    monkeypatch.setattr(vus_e2e, "_password_step", lambda *a: {"ChallengeName": "MFA_SETUP", "Session": "s1"})
    monkeypatch.setattr(vus_e2e, "fresh_totp", lambda secret: "123456")
    idp.associate_software_token.return_value = {"SecretCode": "SECRET", "Session": "s2"}
    idp.verify_software_token.return_value = {"Status": "ERROR"}  # the code expired in flight

    with pytest.raises(AssertionError):
        vus_e2e.create_test_user("pool-1", "client-1", email="vus-e2e-test@example.com")

    idp.admin_delete_user.assert_called_once_with(UserPoolId="pool-1", Username="vus-e2e-test@example.com")


def test_create_test_user_keeps_the_user_when_setup_succeeds(idp, monkeypatch):
    monkeypatch.setattr(vus_e2e, "_password_step", lambda *a: {"ChallengeName": "MFA_SETUP", "Session": "s1"})
    monkeypatch.setattr(vus_e2e, "fresh_totp", lambda secret: "123456")
    idp.associate_software_token.return_value = {"SecretCode": "SECRET", "Session": "s2"}
    idp.verify_software_token.return_value = {"Status": "SUCCESS", "Session": "s3"}

    user = vus_e2e.create_test_user("pool-1", "client-1", email="vus-e2e-test@example.com")

    assert user["username"] == "vus-e2e-test@example.com" and user["totp_secret"] == "SECRET"
    idp.respond_to_auth_challenge.assert_called_once_with(
        ClientId="client-1", ChallengeName="MFA_SETUP", Session="s3", ChallengeResponses={"USERNAME": "vus-e2e-test@example.com"}
    )
    idp.admin_delete_user.assert_not_called()
