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
$ rpeft-torobi lora merge --adapter ruby-lora --output ruby-model
$ rpeft-torobi generate --model ruby-model --prompt "The capital of France is"
```

Requiring `rpeft/torobi` changes nothing by itself; rpeft keeps its Python backend until
`RPEFT::Torobi.use!`.

## Status: 0.0.1, a first step

| | |
| --- | --- |
| `Adapter#merge` | works. An adapter from rpeft, or PEFT's own in its plain LoRA form |
| `Model#generate`, `#chat` | works (opokay) |
| `Adapter#generate` | works, by merging the adapter into a temporary copy of its base once, and generating from that |
| models from the Hub | works, into the cache Python's `huggingface_hub` keeps (safetensors only) |
| `RPEFT.check`, `rpeft doctor` | works |
| `RPEFT::LoRA.train` | **not yet** (`TrainingError`). Next |
| `Model#export_gguf` | **not yet** through this: rpeft still calls llama.cpp's Python converter. `opokay convert` is the replacement |

What it covers is a short list for now: **Qwen2 and Qwen2.5 models** (the architecture torobi and opokay
both read), **on Apple Silicon** (torobi on MLX, opokay on Metal), with an adapter that is a plain LoRA
(rsLoRA, DoRA, trained biases, `modules_to_save` and the like are refused by name rather than merged as
something they are not). The design, and what is and is not decided, is
[docs/rpeft-torobi.md in torobi](https://github.com/takahashim/torobi/blob/main/docs/rpeft-torobi.md).

## Requirements

- Apple Silicon Mac, Ruby 3.3 or newer
- the `torobi` and `opokay` gems, and the `opokay` binary (`OPOKAY_BIN`, or on `PATH`)
- no Python. rpeft's own gemspec asks for the `pycall` gem, which installs with a C compiler and does not
  need Python; it is not loaded unless rpeft's Python backend is used

Until what it needs is released, `Gemfile` takes rpeft, torobi and opokay from the checkouts beside it
(`../torobi-dev` is torobi with `Session#import_adapter!` and the generation files a merged model carries,
which are on branches not merged yet).

## Development

```console
$ bundle install
$ bundle exec rake          # rubocop and the tests
```

The tests write small Qwen2 models for themselves. Those that need opokay's binary or torobi's compiled
extension skip without them.

## License

MIT.
