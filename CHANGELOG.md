# Changelog

## Unreleased

- Llama models are read, beside Qwen2 and Qwen2.5: the trainer's family check takes
  `model_type: llama`, the chat template may be Llama 3's as well as ChatML, a turn ends at
  `<|eot_id|>`, and a merged model stops there. A Llama tokenizer adds a BOS to every text,
  which opokay's does not, so a Llama base is trained on messages data (whose template
  writes the BOS itself) and refused on text or completion data. opokay 0.1.3 is the
  minimum now, the first release whose binary reads Llama.
- torobi 0.1.2 is the minimum now: the tests' safetensors files go through
  `Torobi::ModelFiles::Safetensors`, which 0.1.2 is the first release to hold, rather than a
  header written and read again in the test support.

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
- rpeft (0.5), torobi (`>= 0.1.1`) and opokay (`>= 0.1.2`) come from RubyGems, no longer from GitHub. opokay's
  gem for Apple Silicon carries the `opokay` binary, so it is no longer built from a checkout or put on
  `PATH` (`OPOKAY_BIN` still points at another one), and torobi's carries its compiled extension.
  opokay 0.1.1 splits Qwen2 text as its `tokenizer.json` says (0.1.0 used Qwen3.5's pattern, which keeps
  combining marks with the letters, so Thai and Arabic with harakat trained on other tokens than
  Transformers gives) and reads Qwen2 GGUF files.
  opokay 0.1.2 gives a `prompt`'s continuation as generated, so `generate` with a prompt keeps the
  space it starts with, as the Python backend's does (` To find`, not `To find`).
  torobi 0.1.1 starts a LoRA A within 1 / sqrt(fan_in), as PEFT does (0.1.0 drew it 2.45 times as wide,
  which trained much as a learning rate 2.45 times as high would: Qwen2.5-0.5B on rpeft's example ended
  at a mean loss of 1.107 against the Python backend's 1.385; now 1.368).
- Checkpoints hold only what trains (the adapter and its optimizer state, megabytes, not the model's size).
  Needs a torobi with `checkpoint!(light:)`.
- `rake parity` (`script/parity.rb`) trains the same LoRA on rpeft's Python backend and here with the run's
  chance taken out (PEFT's starting adapter, one order of the examples, no dropout), and fails where they
  differ: the dataset's tokens and labels, each step's loss and learning rate, the trained adapter, and the
  width of the adapter torobi draws. On Qwen2.5-0.5B and rpeft's example, 30 steps agree to the fourth
  decimal of the loss; against torobi 0.1.0 and opokay 0.1.0 it fails on both of their differences. A run
  can start from a given adapter for it (`initial_adapter`, which rpeft does not send).
- The `learning_rate` of a log line is the rate its step was made at, as the Trainer logs it, not the
  next step's: the first line of a run with lr 2e-4 over 30 steps says 1.733e-4 (not 1.667e-4) and the
  last 6.667e-6 (not 0).
