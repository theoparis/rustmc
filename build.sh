#!/usr/bin/env sh
set -e

cargo zigbuild --release --target x86_64-unknown-linux-gnu
cargo zigbuild --release --target aarch64-apple-darwin
cp target/x86_64-unknown-linux-gnu/release/librustmc.so src/main/resources/
cp target/aarch64-apple-darwin/release/librustmc.dylib src/main/resources/
./gradlew build
