#!/usr/bin/env bash

set -euo pipefail
: "${CI_IMAGE_TAG:?CI_IMAGE_TAG is required}"
PYTHON_BIN="python${CI_IMAGE_TAG##*-py}"

rm -rf -- "${BUILD_RUN_ROOT}"
mkdir -p "${BUILD_RUN_ROOT}/dist" "${BUILD_RUN_ROOT}/output"
"${PYTHON_BIN}" -m pip install --disable-pip-version-check build
(
  cd /tmp
  "${PYTHON_BIN}" -m build --wheel \
    --outdir "${BUILD_RUN_ROOT}/dist" "${GITHUB_WORKSPACE}"
)

set +u
source /opt/dtk/env.sh
set -u
: "${PYPI_URL:?Repository variable PYPI_URL is required}"
dtk_version="$(tr -d '.[:space:]' < /opt/dtk/.info/rocm_version)"
ciupload_index_url="${PYPI_URL%/}/open/deps/+simple/"
pypi_authority="${PYPI_URL#*://}"
pypi_authority="${pypi_authority%%/*}"
pypi_trusted_host="${pypi_authority%%:*}"
echo "::add-mask::${PYPI_URL}"
echo "::add-mask::${ciupload_index_url}"
echo "::add-mask::${pypi_trusted_host}"
"${PYTHON_BIN}" -m pip install --disable-pip-version-check --no-cache-dir \
  --index-url "${ciupload_index_url}" \
  --trusted-host "${pypi_trusted_host}" CIUpload
# Shared exclusions: these runtime libraries are provided by DTK or
# pytorch-das and must not be bundled into either manylinux wheel.
excludes=(
  --exclude "libgalaxyhip.so*"
  --exclude "libMIOpen.so*"
  --exclude "librccl.so*"
  --exclude "libhipblas.so*"
  --exclude "libhipfft.so*"
  --exclude "libhiprand.so*"
  --exclude "libhipsolver.so*"
  --exclude "libhipsparse.so*"
  --exclude "libhipnn.so*"
  --exclude "librocblas.so*"
  --exclude "librocfft.so*"
  --exclude "librocrand.so*"
  --exclude "librocsparse.so*"
  --exclude "librocm_smi64.so*"
  --exclude "librocfft-device-*.so*"
  --exclude "libc10.so*"
  --exclude "libc10_hip.so*"
  --exclude "libtorch_cpu.so*"
  --exclude "libtorch_hip.so*"
  --exclude "libtorch_python.so*"
  --exclude "libtorch.so*"
  --exclude "libtorchaudio*"
  --exclude "_torchaudio*"
  --exclude "libavcodec*"
  --exclude "libavdevice*"
  --exclude "libavfilter*"
  --exclude "libavformat*"
  --exclude "libavutil*"
  --exclude "libsox*"
  --exclude "libnibplast.so*"
  --exclude "libnuma.so*"
)
CIUpload REPAIR \
  "${excludes[@]}" \
  --dtk_version "${dtk_version}" \
  --torch_version "${CI_TORCH_VERSION}" \
  --git_commit "${GITHUB_SHA:0:6}" \
  --outputdir "${BUILD_RUN_ROOT}/output" \
  -f "${BUILD_RUN_ROOT}"/dist/*.whl
shopt -s nullglob
repaired_wheels=("${BUILD_RUN_ROOT}"/output/*.whl)
if (( ${#repaired_wheels[@]} != 1 )); then
  echo "ERROR: expected one repaired wheel under ${BUILD_RUN_ROOT}/output, found ${#repaired_wheels[@]}." >&2
  exit 1
fi
