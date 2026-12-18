# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Defence in depth for diagnostics and source identifiers."""

import re

_PRIVATE = re.compile(
    r"(?i)hf_[a-z0-9]{10,}|https?://\S*[?@]\S*|"
    r"\b(?:authorization|bearer|access_token|refresh_token|device_code|password|token|secret)\b"
    r"""["'\s]*[:=]\s*[^\r\n]+|\bbearer\s+\S+"""
)


def redact(text):
    return _PRIVATE.sub("[redacted]", text)
