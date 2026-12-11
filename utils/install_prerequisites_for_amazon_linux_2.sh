#!/bin/bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

# Amazon Linux 2 reached end of support on 30 June 2026. Its glibc (2.26) cannot run Node.js 20,
# which the current AWS CDK CLI needs, so the deployment tools cannot be installed here.
echo "Amazon Linux 2 is no longer supported: the AWS CDK CLI needs Node.js 20 or later, which does not run on it."
echo "Please use Amazon Linux 2023 (make prepare runs utils/install_prerequisites_for_amazon_linux_2023.sh there)."
exit 1
