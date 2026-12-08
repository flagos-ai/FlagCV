# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set(FLAGCV_VALIDATION_HEADERS "${PROJECT_BINARY_DIR}/validation")
set_property(
  DIRECTORY
  APPEND
  PROPERTY CMAKE_CONFIGURE_DEPENDS
           "${PROJECT_SOURCE_DIR}/reference/tolerance.json")
file(READ "${PROJECT_SOURCE_DIR}/reference/tolerance.json"
     FLAGCV_TOLERANCE_JSON)
string(JSON FLAGCV_MAX_ABSOLUTE_ERROR GET "${FLAGCV_TOLERANCE_JSON}"
       max_absolute_error)
configure_file("${PROJECT_SOURCE_DIR}/tests/cpp/common/numerical_policy.hpp.in"
               "${FLAGCV_VALIDATION_HEADERS}/numerical_policy.hpp" @ONLY)
