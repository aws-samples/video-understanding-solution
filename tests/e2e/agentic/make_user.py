# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Test user and cleanup helper for the agentic browser scenarios (see SCENARIOS.md).

    python tests/e2e/agentic/make_user.py create <file>     -> writes {"username", "password", "totp_secret"} to <file>
    python tests/e2e/agentic/make_user.py code <file>       -> current 6-digit TOTP code for the user in <file>
    python tests/e2e/agentic/make_user.py delete <username>
    python tests/e2e/agentic/make_user.py cleanup <video name>

The password and TOTP secret go only to <file>, created new and readable by you alone,
so they don't end up in a terminal log. Delete the file with the user.

Uses the AWS credentials and region of the environment (AWS_PROFILE, AWS_REGION).
"""
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from tests.e2e import vus_e2e  # noqa: E402


def write_private(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f)


def main(argv):
    command, *args = argv
    if command == "code":
        user = json.loads(pathlib.Path(args[0]).read_text())
        print(vus_e2e.fresh_totp(user["totp_secret"]))
        return
    stack = vus_e2e.stack_outputs()
    if command == "create":
        user = vus_e2e.create_test_user(stack["user_pool_id"], stack["user_pool_client_id"])
        write_private(args[0], user)
        print(f"Created {user['username']}; sign-in details are in {args[0]}")
    elif command == "delete":
        vus_e2e.delete_test_user(stack["user_pool_id"], args[0])
    elif command == "cleanup":
        vus_e2e.delete_video(stack["bucket_name"], args[0])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:] or ["help"])
