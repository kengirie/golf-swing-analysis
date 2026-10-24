#!/usr/bin/env bash
set -eu
# 動画は evals/videos/ にまとめて置く
V="$(cd "$(dirname "$0")/../videos" && pwd)"
[ -f "$V/three_swings.mov" ] || { echo "evals/videos/three_swings.mov がありません" >&2; exit 1; }
cp "$V/three_swings.mov" .
