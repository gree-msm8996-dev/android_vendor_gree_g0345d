#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2020, Google Inc.
#
# Author: Paul Elder <paul.elder@ideasonboard.com>
#
# parser.py - Run mojo parser with python3

import os
import sys

import mojom_parser as parser

# Soong sbox builds this tree at its real path (vendor/gree/g0345d/libcamera),
# while the genrule passes the Android platform input root name.
args = list(sys.argv[1:])
for i, arg in enumerate(args):
    if arg == './external/libcamera-upstream':
        args[i] = './vendor/gree/g0345d/libcamera'
parser.Run(args)
