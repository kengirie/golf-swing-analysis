#!/usr/bin/env bash
set -eu
# 動画は evals/videos/ にまとめて置く
V="$(cd "$(dirname "$0")/../videos" && pwd)"
[ -f "$V/base.mov" ] || { echo "evals/videos/base.mov がありません" >&2; exit 1; }
cp "$V/base.mov" .
[ -f "$V/today.mov" ] || { echo "evals/videos/today.mov がありません" >&2; exit 1; }
cp "$V/today.mov" .
