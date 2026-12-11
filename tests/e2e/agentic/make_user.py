# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Test user and cleanup helper for the agentic browser scenarios (see SCENARIOS.md).

    python tests/e2e/agentic/make_user.py create            -> {"username", "password", "totp_secret"}
    python tests/e2e/agentic/make_user.py code <secret>     -> current 6-digit TOTP code
    python tests/e2e/agentic/make_user.py delete <username>
    python tests/e2e/agentic/make_user.py cleanup <video name>

Uses the AWS credentials and region of the environment (AWS_PROFILE, AWS_REGION).
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from tests.e2e import vus_e2e  # noqa: E402


def main(argv):
    command, *args = argv
    if command == "code":
        print(vus_e2e.fresh_totp(args[0]))
        return
    stack = vus_e2e.stack_outputs()
    if command == "create":
        print(json.dumps(vus_e2e.create_test_user(stack["user_pool_id"], stack["user_pool_client_id"])))
    elif command == "delete":
        vus_e2e.delete_test_user(stack["user_pool_id"], args[0])
    elif command == "cleanup":
        vus_e2e.delete_video(stack["bucket_name"], args[0])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:] or ["help"])
