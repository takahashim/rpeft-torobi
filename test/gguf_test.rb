# frozen_string_literal: true

require_relative "test_helper"

# `Model#export_gguf` on this backend: rpeft's own export, with opokay's converter in place of
# llama.cpp's Python one.
class GGUFTest < Minitest::Test
  def setup
    super
    @previous_backend = RPEFT.instance_variable_get(:@backend)
    @previous_runner = RPEFT::GGUF.instance_variable_get(:@runner)
    RPEFT::Torobi::Compat.apply!
    RPEFT.backend = RPEFT::Backend::Torobi.new
    @model = TinyModel.write_model(File.join(@tmp, "model"))
    @out = File.join(@tmp, "model.gguf")
    @calls = []
  end

  def teardown
    RPEFT::GGUF.runner = @previous_runner
    RPEFT.backend = @previous_backend
    super
  end

  # A runner that records what it was asked to run and writes what a tool would write.
  def record_runs
    RPEFT::GGUF.runner = lambda do |argv, env|
      @calls << { argv:, env: }
      target = argv.include?("-o") ? argv[argv.index("-o") + 1] : argv[2]
      File.binwrite(target, "GGUF#{"\0" * 16}")
      ["", true]
    end
  end

  def stub_quantizer
    path = File.join(@tmp, "llama-quantize")
    File.write(path, "#!/bin/sh\n")
    File.chmod(0o755, path)
    path
  end

  def test_the_converter_is_opokay_and_no_llama_cpp_is_needed
    record_runs
    RPEFT::Model.new(path: @model).export_gguf(@out, quantize: :q8_0)

    assert_equal 1, @calls.size
    argv = @calls.first[:argv]

    assert_equal [Opokay::Worker.bin, "convert", @model, "-o"], argv.first(4)
    assert_equal %w[--outtype q8_0], argv.last(2)
    refute_includes argv, "--no-chat-template"
    assert_path_exists @out
    assert_equal "GGUF", File.binread(@out, 4)
  end

  def test_a_llama_model_is_converted_by_the_same_call
    record_runs
    model = TinyModel.write_llama_model(File.join(@tmp, "llama"))
    RPEFT::Model.new(path: model).export_gguf(@out, quantize: :q8_0)

    assert_equal [Opokay::Worker.bin, "convert", model, "-o"], @calls.first[:argv].first(4)
    assert_path_exists @out
  end

  def test_a_model_fine_tuned_on_plain_text_is_exported_without_its_chat_template
    record_runs
    RPEFT::Model.new(path: @model).export_gguf(@out, chat_template: false)

    assert_includes @calls.first[:argv], "--no-chat-template"
  end

  def test_the_types_the_converter_writes_are_passed_through
    %i[f16 bf16 q8_0].each do |type|
      record_runs
      @calls.clear
      out = File.join(@tmp, "m-#{type}.gguf")
      RPEFT::Model.new(path: @model).export_gguf(out, quantize: type)

      assert_equal type.to_s, @calls.first[:argv].last
    end
  end

  def test_a_k_quant_goes_through_a_bf16_file_and_llama_quantize
    record_runs
    quantizer = stub_quantizer
    RPEFT::Model.new(path: @model).export_gguf(@out, quantize: :q4_k_m, llama_quantize: quantizer)

    convert, quantize = @calls.map { |c| c[:argv] }

    assert_equal "bf16", convert.last, "the intermediate is bf16"
    assert_equal quantizer, quantize.first
    assert_equal "Q4_K_M", quantize.last
    assert_equal convert[convert.index("-o") + 1], quantize[1], "the quantizer reads what opokay wrote"
  end

  def test_the_checks_rpeft_makes_are_still_made
    record_runs
    File.write(@out, "exists")

    assert_raises(RPEFT::ConfigurationError) { RPEFT::Model.new(path: @model).export_gguf(@out) }

    adapter = TinyModel.write_adapter(File.join(@tmp, "adapter"))
    FileUtils.cp(File.join(@model, "config.json"), adapter)

    assert_raises(RPEFT::ConfigurationError) do
      RPEFT::Model.new(path: adapter).export_gguf(File.join(@tmp, "other.gguf"))
    end
    assert_empty @calls, "nothing ran"
  end

  def test_a_failed_conversion_is_an_export_error_and_leaves_nothing
    RPEFT::GGUF.runner = ->(_argv, _env) { ["the model is not Qwen2\n", false] }
    error = assert_raises(RPEFT::ExportError) { RPEFT::Model.new(path: @model).export_gguf(@out) }

    assert_match(/opokay convert failed/, error.message)
    assert_match(/not Qwen2/, error.message)
    refute_path_exists @out
    assert_equal ["model"], Dir.children(@tmp).grep(/model|rpeft-gguf/), "no staging directory is left"
  end

  def test_without_this_backend_rpeft_is_as_it_was
    RPEFT.backend = Object.new
    error = assert_raises(RPEFT::DependencyError) { RPEFT::Model.new(path: @model).export_gguf(@out) }

    assert_match(/needs a llama.cpp checkout/, error.message)
  end

  def test_opokay_missing_is_said
    previous = ENV.fetch("OPOKAY_BIN", nil)
    ENV["OPOKAY_BIN"] = File.join(@tmp, "no-opokay")

    assert_match(/opokay is not installed/,
                 assert_raises(RPEFT::DependencyError) do
                   RPEFT::Model.new(path: @model).export_gguf(@out)
                 end.message)
  ensure
    previous ? ENV["OPOKAY_BIN"] = previous : ENV.delete("OPOKAY_BIN")
  end

  # What opokay writes, read as a GGUF file: its header and what it counts.
  def header(path)
    magic, version, tensors, pairs = File.binread(path, 24).unpack("a4 L< Q< Q<")
    { magic:, version:, tensors:, pairs: }
  end

  def test_with_the_real_converter
    skip "no opokay binary" unless File.executable?(Opokay::Worker.bin)
    RPEFT::GGUF.runner = @previous_runner
    RPEFT::GGUF.runner = nil
    RPEFT::Model.new(path: @model).export_gguf(@out, quantize: :q8_0)

    head = header(@out)

    assert_equal "GGUF", head[:magic]
    assert_equal 3, head[:version]
    assert_equal 26, head[:tensors], "the embeddings, 12 in each of two layers, and the final norm (tied)"
    assert_includes File.binread(@out), "tokenizer.chat_template"
  end

  def test_with_the_real_converter_and_no_chat_template
    skip "no opokay binary" unless File.executable?(Opokay::Worker.bin)
    RPEFT::GGUF.runner = nil
    RPEFT::Model.new(path: @model).export_gguf(@out, chat_template: false)

    refute_includes File.binread(@out), "tokenizer.chat_template"
    assert_includes File.binread(@out), "tokenizer.ggml.tokens"
  end
end
