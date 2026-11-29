#!/usr/bin/env bash
set -euo pipefail

rev=5ab33fa94d1d04e903623ae72c95d1696f09f9e8
name=Llama-3.2-3B-Instruct-Q4_K_M.gguf
sha=6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff
url=https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/$rev/$name

dir=$(cd "$(dirname "$0")/.." && pwd)/models
dst=$dir/$name
part=$dst.part

hash_of() {
   if command -v sha256sum >/dev/null; then
      sha256sum "$1" | cut -d' ' -f1
   else
      shasum -a 256 "$1" | cut -d' ' -f1
   fi
}

valid() {
   [[ -f $1 && $(hash_of "$1") == "$sha" ]]
}

mkdir -p "$dir"

if valid "$dst"; then
   echo "$dst"
   exit 0
fi

if ! valid "$part"; then
   curl -fL --retry 3 -C - -o "$part" "$url"
fi

if ! valid "$part"; then
   rm -f "$part"
   echo "checksum mismatch: $name" >&2
   exit 1
fi

mv "$part" "$dst"
echo "$dst"
