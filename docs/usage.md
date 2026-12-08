# Usage details

See the [README](../README.md) for build and run commands.

## What the tool accepts

- `inspect <model.gguf>` reads GGUF v3 headers, shard metadata if present, feed-forward tensor shapes, and WeightPatcher or adapter metadata. Reading a header does not mean this tool can patch the model.
- Both writers accept v1 and v2 `.vlp` files containing `program_ffn_neuron` operations with a gate row, an up row, and a down column. They require all three weights for each neuron. Version numbers identify the file format, not the date or quality of the patch.
- Both writers need an unsplit dense GGUF with `blk.{layer}.ffn_{gate,up,down}.weight` tensors. They can read edited tensors stored as F32, F16, BF16, Q8_0, Q4_K, Q5_K, or Q6_K. Neither writer handles routed or shared experts, adds feed-forward slots, or patches a safetensors or MLX checkpoint.
- Pass `--vlp` more than once to combine patches that address different slots. Both writers refuse collisions unless you explicitly give `--relocate`. Relocation finds a low-norm unused slot or takes the first usable slot from `--quiet-slots <u1,u2,...>` if supplied. Relocation changes the edit; it does not make an out-of-range appended slot usable.
- `export-lora` also accepts `--dtype f32`. Both writers accept `--receipt <new.json>` for a list of the applied slots. The output and receipt must be new, separate paths; neither writer overwrites existing files.

## What goes in a patch file?

A `.vlp` is a JSON file with a `version` number and an `operations` array. Each
`program_ffn_neuron` operation has a zero-based `layer` and `unit` and three
base64 fields: `gate_row_b64`, `up_row_b64`, and `down_col_b64`. Each field
encodes a vector of little-endian 32-bit floats with one value per model hidden
dimension. The patch gives replacement weights, not a delta. The optional
`base_model` name is descriptive; WeightPatcher does not use it to authenticate
the checkpoint.

## What changes in the output?

`patch-gguf` leaves the original file untouched, copies unedited tensors, and
writes the three feed-forward matrices of each edited layer in BF16.
`export-lora` writes the difference from the supplied base as a separate
llama.cpp adapter. It uses F16 by default. Because the two paths round weights
differently, they need not produce identical replies. Load the adapter only on
the original base, not on a model that already contains the edit.

The [ggml MIT notice](../third-party/ggml.LICENSE.txt) accompanies the GGML
format and dequantization code.
