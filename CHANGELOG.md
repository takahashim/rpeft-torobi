# Changelog

## Unreleased

First step: rpeft's backend on torobi and opokay.

- `RPEFT::Torobi.use!` makes it rpeft's backend; `rpeft-torobi` is rpeft's command line on it.
- `merge_lora`: an adapter folded into its base with torobi (`Session#import_adapter!`,
  `export_model!(merge:)`). The result's weights equal `W + (alpha / r) B A`; the checkpoint's other
  files (tokenizer, generation config, chat template) come from the base.
- `generate`, for `Model#generate`, `#chat` and `Adapter#generate`, on opokay's worker. Greedy unless
  `temperature` or `top_p` is given, then sampled with Transformers' defaults for the rest.
- Models by directory, by id from the Hugging Face cache, or fetched from the Hub into that cache.
- `detect_device`, `diagnostics`; `RPEFT.check` and `rpeft doctor` say what this runs on.
- `train_lora`: LoRA fine-tuning on torobi, with the defaults of the Hugging Face `Trainer`. The data is
  cut as rpeft's `_data.py` cuts it (an example is tokenized whole, and the answer is what the text up to
  it does not account for), tokenizing and writing chat templates with opokay. Progress, evaluation each
  epoch, checkpoints and resuming, and the adapter written as PEFT reads it.
- `Model#export_gguf` (and `rpeft export gguf`) with `opokay convert` in place of llama.cpp's Python
  converter and metadata editor. rpeft's own checks and publishing stay; the K-quant types go through
  `llama-quantize` as before. A stand-in for a change to rpeft, applied only by `use!` and only while this
  is the backend in use.
- `rpeft doctor` names opokay as the GGUF converter.
- A base model trained on `messages` has the row of the end-of-turn token trained too (PEFT's
  `trainable_token_indices`), and the merged model's generation config lists it. This replaces the refusal
  `train_lora` had for that case. Needs a torobi with `LoRA.new(tokens:)`.
- `Adapter#generate` has opokay apply the adapter as the model loads (`opokay --lora`) instead of writing
  a merged copy; it falls back to the merge for an opokay without it.
- `merge_lora` writes the merged model in the base's own type (bf16/f16 from `torch_dtype`, else f32), as
  rpeft's Python backend does with `dtype="auto"`, and reports that type. Needs a torobi with
  `export_model!(dtype:)`.
- Checkpoints hold only what trains (the adapter and its optimizer state, megabytes, not the model's size).
  Needs a torobi with `checkpoint!(light:)`.
