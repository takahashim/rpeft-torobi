# rpeft-torobi

[RPEFT](https://github.com/koic/rpeft) without Python.

RPEFT brings LoRA fine-tuning of language models to Ruby, and leaves the work to PyTorch,
Transformers and PEFT through PyCall. It does that behind one seam: a *backend* of five methods.
This is another backend. [torobi](https://github.com/takahashim/torobi) trains and merges (on MLX),
and [opokay](https://github.com/takahashim/opokay) tokenizes, applies chat templates and generates,
so `RPEFT::LoRA::Adapter#merge`, `RPEFT::Model#generate` and `#chat` run with no Python installed.

```ruby
require "rpeft/torobi"
RPEFT::Torobi.use!

adapter = RPEFT::LoRA::Adapter.load("./ruby-lora", base_model: "Qwen/Qwen2.5-0.5B")
model = adapter.merge(output_dir: "./ruby-model") # W = W0 + (alpha / r) B A
model.generate("The capital of France is")
```

Or the command line, which is rpeft's with this backend:

```console
$ rpeft-torobi lora train --model Qwen/Qwen2.5-0.5B --dataset ruby_answers.jsonl --output ruby-lora
$ rpeft-torobi lora merge --adapter ruby-lora --output ruby-model
$ rpeft-torobi generate --model ruby-model --prompt "The capital of France is"
$ rpeft-torobi export gguf --model ruby-model --output ruby-model.gguf
```

Requiring `rpeft/torobi` changes nothing by itself; rpeft keeps its Python backend until
`RPEFT::Torobi.use!`.

## Status: 0.0.1

| | |
| --- | --- |
| `Adapter#merge` | works. An adapter from rpeft, or PEFT's own in its plain LoRA form |
| `Model#generate`, `#chat` | works (opokay) |
| `Adapter#generate` | works: opokay applies the adapter as it loads the model (`--lora`), so no merged copy is written. With an opokay that lacks `--lora`, the adapter is merged into a temporary copy once instead |
| models from the Hub | works, into the cache Python's `huggingface_hub` keeps (safetensors only) |
| `RPEFT.check`, `rpeft doctor` | works |
| `RPEFT::LoRA.train` | works, for `text`, instruction and `messages` data (see below) |
| `Model#export_gguf` | works: `opokay convert` writes the file (f16, bf16, q8_0), with no llama.cpp checkout; the K-quant types still use `llama-quantize` (C++), if it is installed |

Training follows the Hugging Face `Trainer` that rpeft's Python backend drives: AdamW (0.9, 0.999, no
weight decay), a rate that falls in a line to zero, gradients clipped to a norm of 1, a log line every five
steps with the loss averaged over them, an evaluation at the end of each epoch, `checkpoints:` and `resume:`.
On an M2, Qwen2.5-0.5B on rpeft's `ruby_answers.jsonl` with rpeft's defaults (rank 8, 3 epochs, batch 4,
`max_length` 512) takes 17 to 28 seconds (from one run to the next, with what else the Mac holds in memory)
and a peak of 3.7 GiB, and the loss goes from 1.9 to 0.7. A batch that
does not fit is trained in parts whose gradients add up to the batch's
(`RPEFT_TOROBI_PART_TOKENS`, 2048 tokens by default).

**A base model trained on `messages`** (one that never writes the end of a turn) has the row of the chat
template's end-of-turn token trained with the adapter, as rpeft's Python backend does (PEFT's
`trainable_token_indices`). Without it LoRA alone does not teach the model to end its replies: on Qwen2.5-0.5B
the reply to a question runs on to the limit (`# => 1 onDataChange` over and over), and with the row it is
`[1, 2, 3, 4].min` and `# => 1`, then stops. The merged model lists the token among those generation stops at.

It is not the same run as Python's: the random numbers (the order of the examples, the adapter's start, the
dropout masks) are drawn here, from other generators. The arithmetic is the same. With those numbers made the
same (PEFT's start, one order, no dropout), the two runs have the same loss at each step to the fourth decimal
and adapters that differ by less than 1e-3 of what training changed (`rake parity`, below). Every batch is padded
to one length for the run, where the Trainer pads each to its longest; the padding is left out of the loss, so
it changes the speed and not the result. Two things are refused rather than done differently:

- `target_modules` that name the embeddings or the output layer, when the end-of-turn token's row is also to
  be trained (below): rpeft's Python backend leaves the row to LoRA there, which torobi cannot.
- `device: :cpu` and `:cuda`: training is on the Apple GPU.

The GGUF file is the one llama.cpp's own converter writes: every tensor of Qwen2.5-0.5B is the same bytes
(f32, f16, bf16 and Q8_0), and the tokenizer and metadata are the same but for the model's name. This
replaces `convert_hf_to_gguf.py` and `gguf_new_metadata.py` (`chat_template: false` is `--no-chat-template`)
and nothing else of rpeft's export: its checks, and the file written beside its destination and linked into
place, are rpeft's.

What it covers is a short list for now: **Qwen2, Qwen2.5 and Llama models** (the architectures torobi
and opokay both read), **on Apple Silicon** (torobi on MLX, opokay on Metal), with an adapter that is a plain LoRA
(rsLoRA, DoRA, trained biases, `modules_to_save` and the like are refused by name rather than merged as
something they are not). The design, and what is and is not decided, is
[docs/rpeft-torobi.md in torobi](https://github.com/takahashim/torobi/blob/main/docs/rpeft-torobi.md).

## Architecture

rpeft's Ruby side stays as it is; what changes is the backend behind it. Where rpeft's goes through PyCall
to Python, this one calls torobi in the same Ruby process and opokay in a process of its own:

```mermaid
flowchart LR
  subgraph rubyside [Ruby]
    ruby[Ruby application] --> rpeft[RPEFT] --> backend[rpeft-torobi backend]
    cli[rpeft-torobi CLI] --> rpeft
    backend -- "train, merge" --> torobi[torobi]
    backend -- "tokenize, chat template, generate, GGUF" --> opokaygem[opokay gem]
    subgraph ext [torobi's extension]
      engine[torobi engine] --> mlx[MLX]
    end
    torobi --> engine
  end
  subgraph opokayside [opokay process]
    opokay[opokay]
  end
  subgraph devices [Device]
    device[Apple GPU / Metal]
  end
  opokaygem --> opokay
  mlx --> device
  opokay --> device
```

The rpeft-torobi CLI and backend ship in this gem; torobi's engine and MLX come compiled in torobi's gem,
and the `opokay` binary in opokay's. As in rpeft's diagram, arrows show what each part uses at run time.

What the Python libraries did is done here by:

| In rpeft's Python backend | Here |
| --- | --- |
| PEFT (LoRA on the model, adapter files) | torobi (`Torobi::LoRA`, `AdapterFile`), the files as PEFT writes them |
| Transformers (the model, training, merging) | torobi; the Trainer's loop and schedule are rpeft-torobi's (`Trainer`, `Fit`) |
| Transformers (tokenizer, chat template, generation) | opokay (a worker process, JSON over a pipe) |
| Datasets | rpeft-torobi (`DatasetEncoder`, cutting examples as rpeft's `_data.py` does) |
| Accelerate, PyTorch | MLX for training, opokay's own kernels for generation; Apple GPU only |
| huggingface_hub | rpeft-torobi (`Hub`), into the same cache |
| llama.cpp's `convert_hf_to_gguf.py` | `opokay convert` (`llama-quantize` still, for the K-quant types) |

## Requirements

- Apple Silicon Mac, Ruby 3.3 or newer
- the `torobi` and `opokay` gems. opokay's gem for Apple Silicon carries the `opokay` binary, so there is
  nothing to build; `OPOKAY_BIN` points at another one
- no Python. rpeft's own gemspec asks for the `pycall` gem, which installs with a C compiler and does not
  need Python; it is not loaded unless rpeft's Python backend is used

## Development

```console
$ bundle install
$ bundle exec rake          # rubocop and the tests
```

The tests write small Qwen2 and Llama models for themselves. Those that need opokay's binary or torobi's
compiled extension skip without them.

`rake parity` trains the same LoRA on rpeft's Python backend and here, with what is random in a run made
the same in both (the adapter starts where PEFT drew it, the examples come in one order, no dropout), and
fails where the two differ: the dataset's tokens and labels, each step's loss and learning rate, and the
trained adapter. It also checks that the adapter torobi draws itself is as wide as PEFT's. It needs a
Python with rpeft's packages and Qwen2.5-0.5B (from the Hugging Face cache, or fetched):

```console
$ uv venv && uv pip install torch transformers peft datasets accelerate
$ PARITY_DATASET=path/to/rpeft/examples/ruby_answers.jsonl bundle exec rake parity
$ PARITY_ARGS="--epochs 3 --format messages" bundle exec rake parity   # script/parity.rb --help
```

Run it after moving torobi or opokay to another version: each difference it has found so far was in one
of them (the width of torobi's LoRA start, opokay's split of Qwen2 text).

## License

MIT.
