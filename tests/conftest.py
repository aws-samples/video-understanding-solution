# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Shared helpers for loading the Lambda and analyzer modules under test.

Every module in lib/ reads environment variables and creates boto3 clients at
import time, so tests import each module from its file path with a controlled
environment and with boto3.client patched to return mocks.
"""
import importlib.util
import itertools
import json
import os
import secrets
import sys
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LIB = REPO_ROOT / "lib"
_counter = itertools.count()
# Database login for the fake Secrets Manager secret and the local test database. The password is
# made up for each run, so no fixed password lives in the code.
FAKE_DB_USER = "user"
FAKE_DB_PASSWORD = secrets.token_urlsafe(16)

os.environ.setdefault("JSII_RUNTIME_PACKAGE_CACHE", "disabled")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-west-2")
if os.environ.get("VUS_E2E") != "1":
    # Dummy keys keep unit tests away from real AWS. Live e2e runs use the caller's profile instead,
    # and these would take precedence over AWS_PROFILE.
    os.environ.setdefault("AWS_ACCESS_KEY_ID", "testing")
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "testing")


class ClientFactory:
    """Stand-in for boto3.client that hands out one MagicMock per service name."""

    def __init__(self, secret=None):
        self.clients = {}
        self.client_kwargs = {}
        self.secret = secret or {"username": FAKE_DB_USER, "password": FAKE_DB_PASSWORD}

    def __call__(self, service_name=None, *args, **kwargs):
        service_name = service_name or kwargs.get("service_name")
        self.client_kwargs.setdefault(service_name, kwargs)
        if service_name not in self.clients:
            client = mock.MagicMock(name=f"{service_name}-client")
            if service_name == "secretsmanager":
                client.get_secret_value.return_value = {"SecretString": json.dumps(self.secret)}
            # Real exception classes so `except client.exceptions.X` works.
            client.exceptions.ThrottlingException = type("ThrottlingException", (Exception,), {})
            client.exceptions.ParameterNotFound = type("ParameterNotFound", (Exception,), {})
            self.clients[service_name] = client
        return self.clients[service_name]


def load_module(relative_path, env, factory=None):
    """Import lib/<relative_path> as a fresh module with env set and boto3.client mocked."""
    factory = factory or ClientFactory()
    path = LIB / relative_path
    folder = str(path.parent)
    siblings = {p.stem for p in path.parent.glob("*.py") if p != path}
    name = f"vus_under_test_{next(_counter)}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Sibling modules (e.g. main_analyzer/settings.py) are imported by plain name, as in the container.
    # Drop cached copies so each load reads the env and mocks given here.
    for sibling in siblings:
        sys.modules.pop(sibling, None)
    sys.path.insert(0, folder)
    try:
        with mock.patch.dict(os.environ, env), mock.patch("boto3.client", factory):
            sys.modules[name] = module
            spec.loader.exec_module(module)
    finally:
        sys.path.remove(folder)
    module._factory = factory
    module._siblings = {s: sys.modules[s] for s in siblings if s in sys.modules}
    return module


def set_everywhere(monkeypatch, module, attr, value):
    """Patch a module global on the entry module and on every sibling module that imported it."""
    for target in [module, *getattr(module, "_siblings", {}).values()]:
        if hasattr(target, attr):
            monkeypatch.setattr(target, attr, value)


@pytest.fixture
def client_factory():
    return ClientFactory()
