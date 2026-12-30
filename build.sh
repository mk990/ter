#!/bin/sh
set -eu
export CGO_ENABLED=0
mkdir -p dist
for os in darwin linux windows; do
  for arch in amd64 arm64; do
    name="dist/ter-$os-$arch"
    if [ "$os" = windows ]; then name="$name.exe"; fi
    echo "Building $name"
    GOOS="$os" GOARCH="$arch" go build -trimpath -ldflags="-s -w" -o "$name" ./cmd/ter
  done
done
cp README.md dist/
license="$(go list -m -f '{{.Dir}}' github.com/ebitengine/purego)/LICENSE"
cp -f "$license" dist/purego-LICENSE.txt
