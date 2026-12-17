#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
: "${CI_IMAGE_TAG:?CI_IMAGE_TAG is required}"
PYTHON_BIN="python${CI_IMAGE_TAG##*-py}"
PYTORCH_DAS_SPEC=${PYTORCH_DAS_SPEC:-torch}
CI_TEST_TIMEOUT=${CI_TEST_TIMEOUT:-60m}
HCUPROBE_TEST_TIMEOUT=${HCUPROBE_TEST_TIMEOUT:-300}
DTK_ENV_FILE=${DTK_ENV_FILE:-/opt/dtk/env.sh}
: "${PYPI_URL:?Repository variable PYPI_URL is required}"

pypi_url="${PYPI_URL%/}"
dtk_version="${CI_IMAGE_TAG%%-*}"
dtk_version="${dtk_version//./}"
pytorch_das_index_url="${pypi_url}/nightly/dtk${dtk_version}"
if [[ "${dtk_version}" == "2604" || "${dtk_version}" == "2610" ]]; then
  pytorch_das_index_url="${pytorch_das_index_url}/+simple/"
fi
pypi_authority="${pypi_url#*://}"
pypi_authority="${pypi_authority%%/*}"
pytorch_das_trusted_host="${pypi_authority%%:*}"
echo "::add-mask::${PYPI_URL}"
echo "::add-mask::${pytorch_das_index_url}"
echo "::add-mask::${pytorch_das_trusted_host}"
"${PYTHON_BIN}" -m pip install --disable-pip-version-check \
  --upgrade --force-reinstall \
  --index-url "${pytorch_das_index_url}" \
  --trusted-host "${pytorch_das_trusted_host}" \
  "${PYTORCH_DAS_SPEC}"

shopt -s nullglob
wheels=("${BUILD_RUN_ROOT}"/output/*.whl)
if (( ${#wheels[@]} != 1 )); then
  echo "ERROR: expected one repaired wheel under ${BUILD_RUN_ROOT}/output, found ${#wheels[@]}." >&2
  exit 1
fi

PROJECT_WHEEL="${wheels[0]}"

cd "${PROJECT_ROOT}"

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "ERROR: HCU CI must run on Linux." >&2
    exit 1
fi

if [[ ! -f "${DTK_ENV_FILE}" ]]; then
    echo "ERROR: DTK environment file not found: ${DTK_ENV_FILE}" >&2
    exit 1
fi
set +u
# shellcheck disable=SC1090
source "${DTK_ENV_FILE}"
set -u

"${PYTHON_BIN}" -m pip install --disable-pip-version-check --upgrade pip

"${PYTHON_BIN}" -m pip install --disable-pip-version-check \
    onnxruntime protobuf pytest pytest-cov pytest-timeout
if [[ ! -f "${PROJECT_WHEEL}" ]]; then
    echo "ERROR: project wheel not found: ${PROJECT_WHEEL}" >&2
    exit 1
fi
"${PYTHON_BIN}" -m pip install --disable-pip-version-check "${PROJECT_WHEEL}"

export PYTEST_ADDOPTS="${PYTEST_ADDOPTS:-} --timeout=${HCUPROBE_TEST_TIMEOUT} --durations=20"
cd "${PROJECT_ROOT}/test/hcuprobe_test"
timeout --signal=TERM --kill-after=5m "${CI_TEST_TIMEOUT}" \
    "${PYTHON_BIN}" run_ut.py
