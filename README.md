# WeightPatcher

WeightPatcher is a command-line tool that applies small weight-edit files (`.vlp`) to GGUF models. You can use it to bake these changes into a new GGUF or export a small adapter for use with llama.cpp without having to distribute a second copy of the model.

## Build

```
cargo test --release
cargo build --release
```
The binary is `target/release/weight-patcher`.

## Usage

Use a GGUF base model and a `.vlp` patch made for that exact model file. This
repository does not ship either file. The names below are placeholders. If you
have SHA-256 checksums from the patch author, compare them before applying the patch.

```sh
wp=target/release/weight-patcher
base=base.gguf
patch=edit.vlp

shasum -a 256 "$base" "$patch"
"$wp" inspect "$base"
```

To load the patch as a small adapter in llama.cpp:

```sh
"$wp" export-lora --base "$base" --vlp "$patch" --out edit-lora.gguf
llama-server -m "$base" --lora edit-lora.gguf --jinja
```

Or write a separate model and load it without the adapter:

```sh
"$wp" patch-gguf --base "$base" --vlp "$patch" --out patched.gguf
llama-server -m patched.gguf --jinja
```

[Supported files, patch format, and options](docs/usage.md)

## Contributing

PRs accepted but maybe not in a timely manner.

## License

MIT © Sun in Vines LLC
