# frozen_string_literal: true

require "fileutils"

module RPEFT
  module Torobi
    # `W = W0 + (alpha / r) B A`: an adapter folded into its base model, as torobi does it.
    #
    # The base is opened as a run that declares the adapter, the adapter's matrices are read
    # into it (`Session#import_adapter!`), and the engine writes the model with each adapted
    # weight merged. What a model carries beside its weights (tokenizer, config, the generation
    # config that says where a reply ends, the chat template) is copied from the base.
    #
    # The declared adapter is built from the adapter's own config, so what is merged is what was
    # trained: an adapter PEFT wrote with something torobi does not do (rsLoRA, DoRA, trained
    # biases, ...) is refused, by name, and not merged as a plain LoRA.
    class Merger
      # The graph's length is not used: nothing is run, the weights are only read and written.
      SEQ = 8

      def initialize(dtype: :f32)
        @dtype = dtype
      end

      # Returns the dtype the merged weights were written in.
      def merge(base_dir:, adapter_dir:, output_dir:)
        file = ::Torobi::AdapterFile.read(adapter_dir)
        adapter = file.lora
        config = ::Torobi::Models::Llama.from_config_file(File.join(base_dir, "config.json"))
        graph = ::Torobi::Models::Llama.causal_lm(config, seq: SEQ, adapter:, dtype: @dtype)
        run = ::Torobi::GraphConfig.new(models: { m: graph }, train: [])

        FileUtils.mkdir_p(output_dir)
        ::Torobi::Session.open(run, pretrained: { m: base_dir },
                                    fresh: adapter.fresh(run)) do |session|
          session.import_adapter!(adapter_dir, adapter:)
          session.export_model!(output_dir, from: base_dir, merge: adapter, model: "m")
        end
        "float32"
      end
    end
  end
end
