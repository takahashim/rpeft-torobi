# frozen_string_literal: true

require "fileutils"
require "json"

module RPEFT
  module Torobi
    # `train_lora`: a LoRA fine-tune of a Qwen2 or Llama model on torobi, with the defaults of the
    # Hugging Face `Trainer` that rpeft's Python backend drives, so that the same call is the
    # same fine-tune: AdamW (0.9, 0.999, no weight decay), a rate that falls in a line to zero,
    # gradients clipped to a norm of 1, a log line every `logging_steps` steps with the loss
    # averaged over them, and an evaluation at the end of each epoch.
    #
    # What is not the same, and cannot be: the random numbers (the order of the examples and the
    # adapter's start are MLX's), and the batches, which are padded to one length for the run
    # rather than each to its longest (torobi's graph has a fixed length).
    class Trainer
      DEFAULT_TARGETS = %w[q_proj v_proj].freeze # PEFT's for qwen2 and llama
      CLIP = 1.0
      EVAL_BATCH = 8
      # A part of a batch holds at most this many tokens: a batch that does not fit is trained in
      # parts whose gradients add up to the batch's (docs/rpeft-torobi.md section 5.3).
      PART_TOKENS = 2048
      TRAINER_DIR = ".trainer"
      MULTIPLE = 32

      def initialize(config, models: ModelSource, text: Text, now: lambda {
        Process.clock_gettime(Process::CLOCK_MONOTONIC)
      })
        @config = config
        @models = models
        @text_class = text
        @now = now
      end

      def train(&)
        started = @now.call
        check_device
        base = @models.resolve(@config.fetch("base_model"))
        check_family(base)
        text = prepare_text(base)
        train_data = encode(text, @config.fetch("dataset_path"), @config.fetch("dataset_format"),
                            "dataset")
        eval_data = encode_eval(text)
        tokens = tokens_to_train(text)
        text.close
        run(base, train_data, eval_data, tokens, started, &)
      end

      private

      # The adapter a run starts from: `initial_adapter` in the config (which rpeft does not send,
      # as with `part_tokens`), a PEFT adapter of this run's shape, else the one torobi draws. With
      # the start PEFT drew, a run is the Python backend's step for step (script/parity).
      def start_from(session, adapter)
        initial = @config["initial_adapter"]
        session.import_adapter!(initial, adapter:) if initial
      end

      def check_device
        case @config["device"]
        when "cuda"
          raise ConfigurationError, "cuda is not a device torobi trains on (MLX: the Apple GPU)"
        when "cpu"
          raise ConfigurationError,
                "rpeft-torobi trains on the Apple GPU: device: :cpu is not available"
        end
      end

      def check_family(base)
        model_type = JSON.parse(File.read(File.join(base, "config.json")))["model_type"]
        return if %w[qwen2 llama].include?(model_type)

        raise ConfigurationError,
              "#{@config["base_model"]} is a #{model_type.inspect} model; torobi and opokay both " \
              "read Qwen2 and Qwen2.5 (model_type qwen2) and Llama (llama)"
      end

      def prepare_text(base)
        text = @text_class.new(base)
        text.check_template!
        formats = [@config["dataset_format"], @config["eval_dataset_format"]].compact
        text.check_no_bos!(formats:)
        text
      end

      # The rows to train: a base model that never writes the end of a turn would not learn to from
      # LoRA alone, so when it is trained on messages, the row of the chat template's end-of-turn token
      # is trained with the adapter (PEFT's `trainable_token_indices`, as rpeft's Python backend does).
      # None for a model that stops at it already (an instruct model), and for data that has no turns.
      def tokens_to_train(text)
        return [] unless @config["dataset_format"] == "messages" && text.template?

        marker = text.end_of_turn_id
        return [] if marker.nil? || text.stop_ids.include?(marker)

        targets = Array(@config.dig("lora", "target_modules")).map(&:to_s)
        if targets.intersect?(%w[embed_tokens lm_head])
          raise ConfigurationError,
                "target_modules names the embeddings or the output layer, and the end-of-turn token's row " \
                "is trained there too: rpeft-torobi cannot do both"
        end

        [marker]
      end

      def encoder(text, format)
        DatasetEncoder.new(text, format:, max_length: @config.fetch("max_length"),
                                 train_on_prompt: @config.fetch("train_on_prompt", false),
                                 text_field: @config.fetch("text_field", "text"))
      end

      def encode(text, path, format, name) = encoder(text, format).encode(path, name:)

      def encode_eval(text)
        path = @config["eval_dataset_path"]
        return nil unless path

        encode(text, path, @config.fetch("eval_dataset_format", @config["dataset_format"]),
               "eval_dataset")
      end

      def run(base, train_data, eval_data, tokens, started, &on_progress)
        lora = @config.fetch("lora")
        targets = Array(lora["target_modules"] || DEFAULT_TARGETS).map(&:to_s)
        adapter = ::Torobi::LoRA.new(rank: lora.fetch("r"), alpha: lora.fetch("alpha"), on: targets,
                                     dropout: lora.fetch("dropout", 0.0), tokens:)
        model_config = ::Torobi::Models::Llama.from_config_file(File.join(base, "config.json"))
        examples = train_data.examples + (eval_data&.examples || [])
        seq = sequence_length(examples)
        graph = ::Torobi::Models::Llama.causal_lm(model_config, seq:, adapter:)
        run_config = ::Torobi::GraphConfig.new(models: { m: graph },
                                               objective: objective(graph, seq))
        batcher = Batcher.new(model_config, seq, tokens)
        output_dir = @config.fetch("output_dir")

        ::Torobi::Session.open(run_config, pretrained: { m: base }, fresh: adapter.fresh(run_config),
                                           optimizer: optimizer_for(@config.fetch("output_dir")),
                                           seed: @config.fetch("seed", 42)) do |session|
          start_from(session, adapter)
          loop_state = Fit.new(@config, session, batcher, train_data.examples, eval_data&.examples,
                               output_dir, on_progress)
          loop_state.resume if @config["resume_from_checkpoint"]
          loop_state.run
          session.export_adapter!(output_dir, adapter:, base: @config["base_model"],
task_type: "CAUSAL_LM")
          FileUtils.rm_rf(File.join(output_dir, TRAINER_DIR))
          result(loop_state, graph, adapter, train_data, eval_data, started, base)
        end
      rescue ::Torobi::Error, ArgumentError => e
        raise TrainingError, e.message
      end

      def sequence_length(examples)
        longest = examples.map { |e| e.input_ids.size }.max
        [@config.fetch("max_length"), (longest.to_f / MULTIPLE).ceil * MULTIPLE].min
      end

      def objective(graph, seq)
        ::Torobi.objective(m: graph) do |g|
          logits = g.from_model(:m, :logits)
          targets = g.from_batch(:targets, [nil, seq], dtype: :i32)
          kept = g.from_batch(:kept, [nil, seq])
          denominator = g.from_batch(:denominator, [])
          g.output :loss, g.sum(g.cross_entropy(logits, targets) * kept) / denominator
        end
      end

      # The optimizer to open the session with: the one a checkpoint to resume from was written by,
      # else a new one.
      def optimizer_for(output_dir)
        checkpoint = Fit.latest_checkpoint(output_dir) if @config["resume_from_checkpoint"]
        checkpoint ? Fit.recorded_optimizer(checkpoint) : optimizer
      end

      def optimizer
        { kind: :adamw, lr: @config.fetch("learning_rate"), beta1: 0.9, beta2: 0.999, eps: 1e-8,
          weight_decay: 0.0, clip: CLIP }
      end

      def result(state, graph, adapter, train_data, eval_data, started, base)
        specs = graph.parameters
        count = ->(list) { list.sum { |spec| spec.shape.reduce(1, :*) } }
        effective = @config.merge("device" => "mps")
        effective["lora"] = @config.fetch("lora").merge("target_modules" => adapter.on.sort)
        {
          "adapter_path" => @config.fetch("output_dir"), "base_model" => @config.fetch("base_model"),
          "device" => "mps", "dtype" => "float32",
          "train_runtime_seconds" => @now.call - started,
          "final_loss" => state.train_loss, "eval_loss" => state.eval_loss,
          "num_examples" => train_data.examples.size, "skipped_examples" => train_data.skipped,
          "eval_skipped_examples" => eval_data&.skipped, "steps" => state.global_step,
          "trainable_params" => count.call(specs.select(&:trainable)), "total_params" => count.call(specs),
          "history" => state.history, "effective_config" => effective, "model_path" => base
        }
      end

      # Rows of examples as the graph's fields. Every row is padded to one length, on the right:
      # a causal model reads only what is before a position, so the padding needs no mask.
      class Batcher
        attr_reader :seq

        def initialize(model_config, seq, tokens = [])
          @pad = model_config.pad_token_id
          @seq = seq
          # What the graph reads for the rows it trains: the same for every batch.
          return if tokens.empty?

          @columns = ::Torobi::TensorData.from_a([model_config.vocab_size],
                                                 (0...model_config.vocab_size).map(&:to_f))
        end

        # `denominator` is how many positions the loss is a mean over: the whole batch's, so that
        # the parts of a batch add up to the batch's loss.
        def fields(examples, denominator)
          ids = examples.map(&:input_ids)
          targets = examples.map do |e|
            e.input_ids.drop(1) + Array.new(@seq - e.input_ids.size + 1, @pad)
          end
          kept = examples.map { |e| kept_row(e) }
          {
            input_ids: ::Torobi::TensorData.from_a([examples.size, @seq], padded(ids), dtype: :i32),
            targets: ::Torobi::TensorData.from_a([examples.size, @seq], targets.flatten,
                                                 dtype: :i32),
            kept: ::Torobi::TensorData.from_a([examples.size, @seq], kept.flatten),
            denominator: ::Torobi::TensorData.from_a([], [denominator.to_f])
          }.merge(@columns ? { token_columns: @columns } : {})
        end

        # How many positions of these examples the loss reads: a label is predicted from the
        # position before it.
        def positions(examples)
          examples.sum { |e| e.labels.drop(1).count { |l| l != DatasetEncoder::IGNORED } }
        end

        private

        def padded(rows) = rows.map { |ids| ids + Array.new(@seq - ids.size, @pad) }.flatten

        def kept_row(example)
          row = example.labels.drop(1).map { |l| l == DatasetEncoder::IGNORED ? 0.0 : 1.0 }
          row + Array.new(@seq - row.size, 0.0)
        end
      end
    end
  end
end
