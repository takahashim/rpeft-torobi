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
- `train_lora` raises `TrainingError`: not yet.
