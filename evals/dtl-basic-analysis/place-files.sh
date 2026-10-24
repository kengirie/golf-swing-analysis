#!/usr/bin/env bash
set -eu
# 動画は evals/videos/ にまとめて置く
V="$(cd "$(dirname "$0")/../videos" && pwd)"
[ -f "$V/dtl_today.mov" ] || { echo "evals/videos/dtl_today.mov がありません" >&2; exit 1; }
cp "$V/dtl_today.mov" .
