# frozen_string_literal: true

require "fileutils"
require "json"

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
        stored = stored_as(base_dir)
        file = ::Torobi::AdapterFile.read(adapter_dir)
        adapter = file.lora
        config = ::Torobi::Models::Llama.from_config_file(File.join(base_dir, "config.json"))
        graph = ::Torobi::Models::Llama.causal_lm(config, seq: SEQ, adapter:, dtype: @dtype)
        run = ::Torobi::GraphConfig.new(models: { m: graph }, train: [])

        FileUtils.mkdir_p(output_dir)
        ::Torobi::Session.open(run, pretrained: { m: base_dir },
                                    fresh: adapter.fresh(run)) do |session|
          session.import_adapter!(adapter_dir, adapter:)
          session.export_model!(output_dir, from: base_dir, merge: adapter, model: "m", dtype: stored.first)
        end
        stop_at_end_of_turn(base_dir, output_dir, adapter)
        stored.last
      end

      private

      # What the merged weights are written as: the base's own type, as rpeft's Python backend
      # does (`dtype="auto"`), so a bf16 model does not come out twice its size. The sum is
      # computed in f32 and rounded once. [torobi's name, the name rpeft is told].
      def stored_as(base_dir)
        config = JSON.parse(File.read(File.join(base_dir, "config.json")))
        case (config["torch_dtype"] || config["dtype"]).to_s
        when "bfloat16" then [:bf16, "bfloat16"]
        when "float16" then [:f16, "float16"]
        else [:f32, "float32"]
        end
      end

      # A model whose end-of-turn row was trained now writes that token, so any tool that reads the
      # generation config stops there, as instruct models ship it (rpeft's Python backend does the
      # same: the token first, then what the config listed).
      def stop_at_end_of_turn(base_dir, output_dir, adapter)
        return unless adapter.tokens?

        text = Text.new(base_dir)
        marker = text.end_of_turn_id
        return unless marker && adapter.tokens.include?(marker)

        listed = text.stop_ids
        return if listed.include?(marker)

        path = File.join(output_dir, "generation_config.json")
        config = File.file?(path) ? JSON.parse(File.read(path)) : {}
        File.write(path, JSON.pretty_generate(config.merge("eos_token_id" => [marker] + listed)))
      ensure
        text&.close
      end
    end
  end
end
