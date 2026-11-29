# frozen_string_literal: true

require_relative "test_helper"

# The real opokay worker on a model small enough to write for the test: that the requests this
# sends are ones opokay accepts, and that what it answers is what rpeft reads.
class WorkerTest < Minitest::Test
  def setup
    super
    unless File.executable?(Opokay::Worker.bin)
      skip "no opokay binary (cargo build --release -p opokay, or OPOKAY_BIN)"
    end
    @model = TinyModel.write_model(File.join(@tmp, "model"))
    @generator = RPEFT::Torobi::Generator.new
  end

  def teardown
    @generator&.close
    super
  end

  def test_a_prompt_is_continued
    result = @generator.generate("model" => @model, "prompt" => "hello", "max_new_tokens" => 5,
                                 "device" => "cpu")

    assert_kind_of String, result["completion"]
    assert_includes 1..5, result["new_tokens"]
  end

  def test_greedy_decoding_repeats_itself
    request = { "model" => @model, "prompt" => "hello", "max_new_tokens" => 6, "device" => "cpu" }

    assert_equal @generator.generate(request)["completion"],
                 @generator.generate(request)["completion"]
  end

  def test_the_same_seed_samples_the_same_text
    request = { "model" => @model, "prompt" => "hello", "max_new_tokens" => 6, "device" => "cpu",
                "temperature" => 1.0, "seed" => 7 }

    assert_equal @generator.generate(request)["completion"],
                 @generator.generate(request)["completion"]
  end

  def test_a_chat_is_answered
    chat = { "model" => @model, "messages" => [{ "role" => "user", "content" => "hi" }],
             "max_new_tokens" => 4, "device" => "cpu" }

    assert_kind_of String, @generator.generate(chat)["completion"]
  end

  # What an adapter on its base does is what the merged model does: opokay applies the adapter as
  # the model loads, and the model with it merged in (torobi's merge) is the same weights.
  def test_an_adapter_applied_as_the_model_loads_is_the_merged_model
    skip "torobi's extension is not compiled" unless defined?(::Torobi::Session)
    adapter = TinyModel.write_adapter(File.join(@tmp, "adapter"))
    request = { "model" => @model, "prompt" => "hello", "max_new_tokens" => 8, "device" => "cpu" }
    merged = File.join(@tmp, "merged")
    RPEFT::Torobi::Merger.new.merge(base_dir: @model, adapter_dir: adapter, output_dir: merged)

    plain = @generator.generate(request)["completion"]
    applied = @generator.generate(request.merge("adapter_path" => adapter))["completion"]
    folded = @generator.generate(request.merge("model" => merged))["completion"]

    assert_equal folded, applied
    refute_equal plain, applied, "random weights of this size change what is said"
  end
end
