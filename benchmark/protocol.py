# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Measurement settings shared by the Python and C++ benchmark runners."""

import json
from pathlib import Path

PROTOCOL = json.loads(Path(__file__).with_suffix(".json").read_text())
