# frozen_string_literal: true

require "digest"
require "fileutils"
require "tmpdir"

module RPEFT
  module Torobi
    # Text generation on opokay's `worker` (a child process, JSON lines): rpeft's `Model#generate`
    # and `#chat`, and `Adapter#generate`.
    #
    # A worker holds one model, and loading it is most of what a short generation costs, so one
    # is kept for each model, and closed when the process ends. Its KV cache is sized when it is
    # opened, so a prompt that would not fit has the model opened again with a larger one.
    #
    # **Decoding is rpeft's.** Greedy unless `temperature` or `top_p` is given (the worker's own
    # default is to sample at 0.7); given either, it samples as Transformers does, whose
    # defaults for what is not given are a temperature of 1, a `top_p` of 1 and a `top_k` of 50.
    class Generator
      MIN_KV = 2048
      TOP_K = 50

      def initialize(worker: ::Opokay::Worker, merger: Merger.new, models: ModelSource)
        @worker = worker
        @merger = merger
        @models = models
        @workers = {}
        @merged = {}
        @lock = Mutex.new
        at_exit { close }
      end

      # `config` is what rpeft's Generation.run sends: model, prompt or messages, max_new_tokens,
      # device, temperature, top_p, seed and, for an adapter on its base, adapter_path.
      def generate(config)
        @lock.synchronize { run(config) }
      end

      def close
        @workers.each_value { |entry| entry[:worker].close }
        @workers.clear
        @merged.each_value { |dir| FileUtils.rm_rf(dir) }
        @merged.clear
      end

      private

      def run(config)
        device = config.fetch("device", "cpu")
        if device == "cuda"
          raise GenerationError,
                "cuda is not a device opokay runs on (Metal on a Mac, Vulkan elsewhere, or cpu)"
        end

        request = request_for(config)
        result =
          begin
            generate_on(target_for(config), config, request)
          rescue Opokay::Error
            raise unless config["adapter_path"] && !@merge_instead

            # An opokay that does not take `--lora` (or does not take this adapter): the model with
            # the adapter merged in is the same model. Said once, and kept for what follows.
            @merge_instead = true
            generate_on(target_for(config), config, request)
          end

        { "completion" => result.text.to_s, "model" => config["model"], "device" => device,
          "new_tokens" => result.output_tokens }
      rescue Opokay::Error => e
        raise GenerationError, e.message
      end

      # What a worker is opened on: a model directory, and an adapter to apply to it as it loads.
      Target = Data.define(:dir, :cpu, :lora)

      # The model, with the adapter applied by opokay as it loads (no merged copy is written), or,
      # when opokay cannot do that, the model with the adapter merged in, which is made once and
      # kept while the process lives.
      def target_for(config)
        base = @models.resolve(config.fetch("model"))
        cpu = config.fetch("device", "cpu") == "cpu"
        adapter = config["adapter_path"]
        return Target.new(base, cpu, nil) unless adapter

        adapter_stamp(adapter)
        return Target.new(base, cpu, File.expand_path(adapter)) unless @merge_instead

        Target.new(merged(base, adapter), cpu, nil)
      end

      def merged(base, adapter)
        key = [base, *adapter_stamp(adapter)].join("\0")
        @merged[key] ||= begin
          out = Dir.mktmpdir("rpeft-torobi-merged-")
          @merger.merge(base_dir: base, adapter_dir: adapter, output_dir: out)
          out
        rescue StandardError
          FileUtils.rm_rf(out) if out
          raise
        end
      end

      def generate_on(target, config, request)
        worker = worker_for(target, need: need_tokens(target, config, request))
        worker.generate(**request)
      end

      def adapter_stamp(adapter)
        %w[adapter_config.json adapter_model.safetensors].map do |name|
          file = File.join(adapter, name)
          raise GenerationError, "#{file} is missing" unless File.file?(file)

          Digest::SHA256.hexdigest("#{File.size(file)}:#{File.mtime(file).to_f}:#{file}")
        end
      end

      def request_for(config)
        request = { max_new: config.fetch("max_new_tokens", 64), **sampling(config) }
        if config["messages"]
          request.merge(messages: config["messages"].map { |m| m.transform_keys(&:to_sym) })
        else
          request.merge(prompt: config.fetch("prompt"))
        end
      end

      def sampling(config)
        temperature = config["temperature"]
        top_p = config["top_p"]
        return { temp: 0.0 } if temperature.nil? && top_p.nil?

        sampling = { temp: temperature || 1.0, top_p: top_p || 1.0, top_k: TOP_K }
        sampling[:seed] = config["seed"] if config["seed"]
        sampling
      end

      # The prompt's length and what it may grow by, counted by the model's own tokenizer.
      def need_tokens(target, _config, request)
        counter = open_worker(target)[:worker]
        used =
          if request[:messages]
            counter.render(request[:messages])["tokens"]
          else
            counter.count([request[:prompt]]).first
          end
        used + request[:max_new] + 16
      end

      # A worker not yet loaded answers `count` and `render` from the tokenizer alone, so the
      # length is known before the model is read. Kept for the model's `load` that follows.
      def open_worker(target)
        @workers[target] ||= begin
          args = []
          args << "--cpu" if target.cpu
          args.push("--lora", target.lora) if target.lora
          { worker: @worker.open(target.dir, *args, log: nil), kv: nil }
        end
      end

      def worker_for(target, need:)
        entry = open_worker(target)
        if entry[:kv] && entry[:kv] < need
          entry[:worker].close
          @workers.delete(target)
          entry = open_worker(target)
        end
        unless entry[:kv]
          kv = [MIN_KV, 2**Math.log2(need).ceil].max
          entry[:worker].load(kv_tokens: kv, slots: 1)
          entry[:kv] = kv
        end
        entry[:worker]
      end
    end
  end
end
