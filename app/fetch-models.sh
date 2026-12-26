#!/bin/sh
# Downloads the models into $MODELS. Files that are already there are kept.
set -eu
: "${MODELS:?set MODELS to the directory for the model files}"

get() {
    [ -e "$MODELS/$1" ] && return
    echo "downloading $1"
    mkdir -p "$(dirname "$MODELS/$1")"
    curl -fsSL --retry 5 -o "$MODELS/$1.part" "$3"
    echo "$2  $MODELS/$1.part" | sha256sum -c -
    mv "$MODELS/$1.part" "$MODELS/$1"
}

# The revision is part of the path, so a new revision downloads anew.
labse=https://huggingface.co/sentence-transformers/LaBSE/resolve/836121a0533e5664b21c7aacc5d22951f2b8b25b
get LaBSE-836121a/model.onnx 2a48ae86b3ef337ea47916915386180fe97ecbb73f0797b6f6b5550bb05c4979 "$labse/onnx/model.onnx"
get LaBSE-836121a/tokenizer.json d09046654dc5151fc313613f16768b6ecc1e5e3bddbc9c8aca209a5f23fe3cd3 "$labse/tokenizer.json"
get LaBSE-836121a/dense.safetensors f866c945fa2147ce4940c8ead0b4b20af4217e0f4664bd35f41c2a0967c4fe77 "$labse/2_Dense/model.safetensors"
get cohere-transcribe-2.0-Q8_0-c5ee570.gguf 5541edf296d1c2eac72aa299d653ad750dc1161c8986e1a3df560c3f1507d9ca \
    https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf/resolve/c5ee570b152bafdede71a08da15a10526d889209/cohere-transcribe-2.0-Q8_0.gguf
