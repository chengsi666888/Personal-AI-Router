<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Assembling an ONNX Runtime SDK

The `onnxrt` subpackage links against ONNX Runtime through cgo. The default build
does not, so this is only needed to build or test with `-tags onnxrt`.

## Why not the release tarball

The official release archive (`onnxruntime-osx-arm64-1.32.0.tgz`, 38 MB) downloaded
at roughly 26 KB/s here and timed out after 900 s, having received 23 MB. The
shared library is also inside the `onnxruntime` Python wheel, which pip fetches
from a fast mirror, so the SDK is assembled from the wheel plus the two headers
the binding includes.

## macOS / Linux

```bash
ORT_VERSION=1.32.0
DEST="$HOME/.local/onnxruntime"
mkdir -p "$DEST/lib" "$DEST/include"

# 1. Shared library from the Python wheel (already installed by the probe venv).
#    macOS: libonnxruntime*.dylib   Linux: libonnxruntime.so*
DYLIB=$(find "$HOME/pair-gaia/.venv" -name "libonnxruntime*.dylib" | head -1)
cp -f "$DYLIB" "$DEST/lib/libonnxruntime.dylib"

# 2. Headers from the release tag (small files, fast enough).
BASE="https://raw.githubusercontent.com/microsoft/onnxruntime/v$ORT_VERSION/include/onnxruntime/core/session"
for H in onnxruntime_c_api.h onnxruntime_cxx_api.h onnxruntime_float16.h; do
  curl -fsSL --retry 3 "$BASE/$H" -o "$DEST/include/$H"
done
```

## Windows

`pip install onnxruntime` puts `onnxruntime.dll` (and `onnxruntime_providers_shared.dll`)
under `%VIRTUAL_ENV%\Lib\site-packages\onnxruntime\capi\`. Copy those beside the
executable, and fetch the same headers from the URL above.

## Building and testing

```bash
export ORT="$HOME/.local/onnxruntime"
CGO_CFLAGS="-I$ORT/include" \
CGO_LDFLAGS="-L$ORT/lib -lonnxruntime" \
  go test -tags onnxrt ./latency-prediction/decode/onnxrt -count=1
```

At run time the classifier receives the library path explicitly
(`onnxrt.Config.LibraryPath`); nothing reads an environment variable, so a missing
library surfaces as a configuration error naming the path it expected.

## Version pinning

`onnxruntime_go v1.38.0` is built against the ONNX Runtime 1.32 C API. Moving
either side means rebuilding with `-tags onnxrt` and re-running the parity test
against the Python reference.

## Regenerating the parity fixture

`testdata/golden_buckets.jsonl.gz` holds the Python reference bucket for 1000
prompts. It is derived from the exported model and contains sample prompts, so it
is not in the repository; `TestClassifier_MatchesPythonBuckets` skips without it.

Regenerate it on a machine that has the export:

```bash
cd analysis/pair-length-probe
python -m probe.gen_golden_buckets --export out/export --out out/golden_buckets.jsonl.gz
gzip -dc out/golden_buckets.jsonl.gz > /dev/null   # sanity check
```
