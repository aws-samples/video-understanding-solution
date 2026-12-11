# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""VPC with public, private-with-egress and isolated subnets."""
from aws_cdk import (
    aws_ec2 as _ec2,
)


def create_network(
    self,
    construct_id,
):
    """VPC with public, private-with-egress and isolated subnets."""
    # VPC
    vpc = _ec2.Vpc(self, f"Vpc",
      ip_addresses         = _ec2.IpAddresses.cidr("10.120.0.0/16"),
      max_azs              = 3,
      enable_dns_support   = True,
      enable_dns_hostnames = True,
      nat_gateways=1,
      vpc_name=f"{construct_id}-VPC",
      subnet_configuration = [
        _ec2.SubnetConfiguration(
          cidr_mask   = 24,
          name        = 'public',
          subnet_type = _ec2.SubnetType.PUBLIC,
        ),
        _ec2.SubnetConfiguration(
          cidr_mask   = 24,
          name        = 'private_with_egress',
          subnet_type = _ec2.SubnetType.PRIVATE_WITH_EGRESS,
        ),
        _ec2.SubnetConfiguration(
          cidr_mask   = 24,
          name        = 'private',
          subnet_type = _ec2.SubnetType.PRIVATE_ISOLATED,
        )
      ]
    )
    vpc.add_flow_log("FlowLogS3")
    private_subnets =  _ec2.SubnetSelection(subnet_type=_ec2.SubnetType.PRIVATE_ISOLATED)
    private_with_egress_subnets = _ec2.SubnetSelection(subnet_type=_ec2.SubnetType.PRIVATE_WITH_EGRESS)

    return private_subnets, private_with_egress_subnets, vpc
