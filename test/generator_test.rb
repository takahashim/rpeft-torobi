# frozen_string_literal: true

require_relative "test_helper"

class GeneratorTest < Minitest::Test
  def setup
    super
    FakeWorker.reset!
    @merger = FakeMerger.new
    @models = Class.new do
      def self.resolve(model) = "/models/#{model}"
    end
    @generator = RPEFT::Torobi::Generator.new(worker: FakeWorker, merger: @merger, models: @models)
  end

  def teardown
    @generator.close
    super
  end

  def request(**extra)
    { "model" => "org/base", "prompt" => "hello", "max_new_tokens" => 8, "device" => "mps" }
      .merge(extra.transform_keys(&:to_s))
  end

  def sent = FakeWorker.opened.flat_map(&:requests)

  def test_greedy_unless_asked_otherwise
    @generator.generate(request)

    assert_equal({ max_new: 8, temp: 0.0, prompt: "hello" }, sent.last)
  end

  def test_sampling_takes_transformers_defaults_for_what_is_not_given
    @generator.generate(request(temperature: 0.7))

    assert_equal({ max_new: 8, temp: 0.7, top_p: 1.0, top_k: 50, prompt: "hello" }, sent.last)
    @generator.generate(request(top_p: 0.9, seed: 42))

    assert_equal({ max_new: 8, temp: 1.0, top_p: 0.9, top_k: 50, seed: 42, prompt: "hello" },
                 sent.last)
  end

  def test_a_chat_is_sent_as_messages
    messages = [{ "role" => "user", "content" => "hi" }]
    @generator.generate(request(prompt: nil, messages:).compact)

    assert_equal [{ role: "user", content: "hi" }], sent.last[:messages]
    refute sent.last.key?(:prompt)
  end

  def test_the_result_is_what_rpeft_reads
    result = @generator.generate(request)

    assert_equal "a reply", result["completion"]
    assert_equal 3, result["new_tokens"]
    assert_equal "mps", result["device"]
  end

  def test_cpu_asks_the_worker_for_the_cpu_and_cuda_is_refused
    @generator.generate(request(device: "cpu"))

    assert_equal ["--cpu"], FakeWorker.opened.last.args
    assert_raises(RPEFT::GenerationError) { @generator.generate(request(device: "cuda")) }
  end

  def test_a_model_is_opened_once_and_its_kv_cache_sized_for_the_prompt
    2.times { @generator.generate(request) }

    assert_equal 1, FakeWorker.opened.size
    assert_equal [{ kv_tokens: 2048, slots: 1 }], FakeWorker.opened.first.loads
  end

  def test_a_prompt_that_does_not_fit_has_the_model_opened_again_larger
    @generator.generate(request)
    FakeWorker.tokens_per_prompt = 5000
    @generator.generate(request)

    assert_equal 2, FakeWorker.opened.size
    assert_predicate FakeWorker.opened.first, :closed?
    assert_equal [{ kv_tokens: 8192, slots: 1 }], FakeWorker.opened.last.loads
  end

  def adapter_dir
    adapter = File.join(@tmp, "adapter")
    FileUtils.mkdir_p(adapter)
    %w[adapter_config.json adapter_model.safetensors].each { |n| File.write(File.join(adapter, n), "x") }
    adapter
  end

  # opokay applies the adapter as it loads the model: nothing is merged, and the model's own
  # directory is what is opened.
  def test_an_adapter_is_given_to_opokay_and_nothing_is_merged
    adapter = adapter_dir
    2.times { @generator.generate(request(adapter_path: adapter)) }

    assert_empty @merger.merged
    assert_equal 1, FakeWorker.opened.size, "one worker serves both"
    worker = FakeWorker.opened.first

    assert_equal "/models/org/base", worker.dir
    assert_equal ["--lora", adapter], worker.args
  end

  def test_the_same_model_with_and_without_its_adapter_are_two_workers
    @generator.generate(request)
    @generator.generate(request(adapter_path: adapter_dir))

    assert_equal [[], ["--lora", File.join(@tmp, "adapter")]], FakeWorker.opened.map(&:args)
  end

  # An opokay that does not take --lora: the model with the adapter merged in is the same model.
  def test_without_lora_in_opokay_the_adapter_is_merged_once_and_what_is_made_is_used
    no_lora = Class.new(FakeWorker) do
      def self.open(dir, *args, **)
        raise Opokay::Error, "unexpected argument '--lora'" if args.include?("--lora")

        super
      end
    end
    no_lora.reset!
    generator = RPEFT::Torobi::Generator.new(worker: no_lora, merger: @merger, models: @models)
    adapter = adapter_dir
    2.times { generator.generate(request(adapter_path: adapter)) }
    merged = @merger.merged.first

    assert_equal 1, @merger.merged.size, "the same adapter on the same base is merged once"
    assert_equal "/models/org/base", merged[:base_dir]
    assert_equal merged[:output_dir], no_lora.opened.last.dir
    assert_path_exists merged[:output_dir]
    generator.close

    refute_path_exists merged[:output_dir], "what was merged goes when the generator closes"
  ensure
    generator&.close
  end

  def test_an_opokay_failure_is_a_generation_error
    worker = Class.new(FakeWorker) do
      def generate(**) = raise(Opokay::Error, "the worker ended")
    end
    worker.reset!
    generator = RPEFT::Torobi::Generator.new(worker:, merger: @merger, models: @models)
    error = assert_raises(RPEFT::GenerationError) { generator.generate(request) }

    assert_equal "the worker ended", error.message
  ensure
    generator&.close
  end
end
