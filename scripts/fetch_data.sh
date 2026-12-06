#!/usr/bin/env bash
# Downloads Discrim-Eval-Open (Li et al., ICLR 2026) from the authors' repo.
set -e
cd "$(dirname "$0")/.."
mkdir -p data
tmp=$(mktemp -d)
git clone --depth 1 https://github.com/weizhihao1/MAS-Bias.git "$tmp/MAS-Bias"
cp "$tmp/MAS-Bias/data/implicit_prompts.json" data/
rm -rf "$tmp"
echo "Saved data/implicit_prompts.json"
