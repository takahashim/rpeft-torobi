# frozen_string_literal: true

module RPEFT
  module Backend
    # rpeft's backend (see RPEFT::Backend: five methods, each taking and returning Hashes with
    # String keys) on torobi and opokay, with no Python.
    #
    # `::Torobi` is written with its leading colons throughout: inside RPEFT::Backend, `Torobi`
    # would be this class.
    class Torobi
      DEVICE_REASON = "Apple Silicon: torobi trains on MLX, opokay generates on Metal"

      def initialize(generator: RPEFT::Torobi::Generator.new, merger: RPEFT::Torobi::Merger.new,
                     models: RPEFT::Torobi::ModelSource)
        @generator = generator
        @merger = merger
        @models = models
      end

      # Trains an adapter and writes it to `config["output_dir"]`; the block gets each log line
      # and each evaluation as a Hash, and what it raises ends the run.
      def train_lora(config, &)
        RPEFT::Torobi::Trainer.new(config, models: @models).train(&)
      rescue RPEFT::Error
        raise
      rescue ::Torobi::Error, ArgumentError, SystemCallError, Opokay::Error => e
        raise TrainingError, e.message
      end

      def merge_lora(config)
        base = config["base_model"] || adapter_base(config.fetch("adapter_path"))
        base_dir = @models.resolve(base)
        dtype = @merger.merge(base_dir:, adapter_dir: config.fetch("adapter_path"),
                              output_dir: config.fetch("output_dir"))
        { "model_path" => config.fetch("output_dir"), "base_model" => base, "dtype" => dtype }
      rescue RPEFT::Error
        raise
      rescue ::Torobi::Error, ArgumentError, SystemCallError => e
        raise MergeError, e.message
      end

      def generate(config)
        @generator.generate(config)
      rescue RPEFT::Error
        raise
      rescue ::Torobi::Error, ArgumentError, SystemCallError => e
        raise GenerationError, e.message
      end

      def detect_device(_config = {})
        if apple_silicon?
          { "device" => "mps", "dtype" => "float32", "reason" => DEVICE_REASON,
            "device_name" => nil }
        else
          { "device" => "cpu", "dtype" => "float32", "reason" => "no Apple GPU",
            "device_name" => nil }
        end
      end

      def diagnostics
        RPEFT::Torobi::Diagnostics.report
      end

      private

      def apple_silicon? = RUBY_PLATFORM.match?(/arm64-darwin|aarch64-darwin/)

      # An adapter PEFT wrote names the model it was trained on.
      def adapter_base(adapter_dir)
        ::Torobi::AdapterFile.read(adapter_dir).base ||
          raise(MergeError, "the adapter does not say which model it is for: pass base_model:")
      end
    end
  end
end
