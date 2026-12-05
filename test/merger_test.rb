# frozen_string_literal: true

require_relative "test_helper"

class MergerTest < Minitest::Test
  def setup
    super
    skip "torobi's extension is not compiled" unless defined?(::Torobi::Session)
    @base = TinyModel.write_model(File.join(@tmp, "base"))
    @adapter_tensors = TinyModel.adapter_tensors
    @adapter = TinyModel.write_adapter(File.join(@tmp, "adapter"), tensors: @adapter_tensors)
    @out = File.join(@tmp, "merged")
  end

  def merge
    RPEFT::Torobi::Merger.new.merge(base_dir: @base, adapter_dir: @adapter, output_dir: @out)
  end

  # W + (alpha / r) B A, by hand, for one adapted weight.
  def merged_weight(path, base)
    a = @adapter_tensors["#{path}.lora_A.weight"]
    b = @adapter_tensors["#{path}.lora_B.weight"]
    w = base.fetch("#{path}.weight")
    rows, cols = w[:shape]
    rank = a[:shape][0]
    scale = TinyModel::ALPHA / TinyModel::RANK
    Array.new(rows * cols) do |n|
      i, j = n.divmod(cols)
      w[:data][n] + (scale * (0...rank).sum do |k|
        b[:data][(i * rank) + k] * a[:data][(k * cols) + j]
      end)
    end
  end

  def test_the_adapted_weights_are_w_plus_scale_b_a
    assert_equal "float32", merge
    base = TinyModel.read_safetensors(File.join(@base, "model.safetensors"))
    merged = TinyModel.read_safetensors(File.join(@out, "model.safetensors"))

    paths = @adapter_tensors.keys.map { |k| k.sub(/\.lora_[AB]\.weight\z/, "") }.uniq

    assert_equal 4, paths.size, "q_proj and v_proj in each of two layers"
    paths.each do |path|
      want = merged_weight(path, base)
      worst = want.zip(merged.fetch("#{path}.weight")[:data]).map { |x, y| (x - y).abs }.max

      assert_operator worst, :<, 1e-6, "#{path} differs from W + scale * B * A by #{worst}"
    end
  end

  # A Llama base: no bias tensors to carry, and the embeddings tied, so the merged model
  # has neither a bias nor an output weight the base did not.
  def test_a_llama_model_merges
    @base = TinyModel.write_llama_model(File.join(@tmp, "llama"))
    @adapter_tensors = TinyModel.llama_adapter_tensors
    @adapter = TinyModel.write_adapter(File.join(@tmp, "llama-adapter"), tensors: @adapter_tensors)
    @out = File.join(@tmp, "llama-merged")

    assert_equal "float32", merge
    base = TinyModel.read_safetensors(File.join(@base, "model.safetensors"))
    merged = TinyModel.read_safetensors(File.join(@out, "model.safetensors"))

    assert_equal base.keys.sort, merged.keys.sort
    path = "model.layers.0.self_attn.q_proj"
    want = merged_weight(path, base)
    worst = want.zip(merged.fetch("#{path}.weight")[:data]).map { |x, y| (x - y).abs }.max

    assert_operator worst, :<, 1e-6, "#{path} differs from W + scale * B * A by #{worst}"
  end

  # A bf16 model is merged into a bf16 model, as rpeft's Python backend does (dtype="auto"): half
  # the size, and each weight W + (alpha / r) B A rounded once, to bf16.
  def test_a_bf16_base_is_merged_into_a_bf16_model
    config = JSON.parse(File.read(File.join(@base, "config.json"))).merge("torch_dtype" => "bfloat16")
    File.write(File.join(@base, "config.json"), JSON.generate(config))

    assert_equal "bfloat16", merge
    base = TinyModel.read_safetensors(File.join(@base, "model.safetensors"))
    merged = TinyModel.read_safetensors(File.join(@out, "model.safetensors"))

    assert_equal ["BF16"], merged.values.map { |t| t[:dtype] }.uniq
    path = @adapter_tensors.keys.first.sub(/\.lora_[AB]\.weight\z/, "")
    want = merged_weight(path, base)
    worst = want.zip(merged.fetch("#{path}.weight")[:data]).map { |x, y| (x - y).abs / [x.abs, 1e-3].max }.max

    assert_operator worst, :<, 2**-7, "within bf16's rounding of the sum: #{worst}"
  end

  def test_what_the_adapter_does_not_touch_is_the_bases
    merge
    base = TinyModel.read_safetensors(File.join(@base, "model.safetensors"))
    merged = TinyModel.read_safetensors(File.join(@out, "model.safetensors"))
    adapted = @adapter_tensors.keys.map { |k| k.sub(/\.lora_[AB]\.weight\z/, ".weight") }

    untouched = base.keys - adapted

    refute_empty untouched
    untouched.each { |name| assert_equal base[name][:data], merged[name][:data], name }
    assert_equal base.keys.sort, merged.keys.sort, "no adapter matrix is left in the merged model"
  end

  def test_the_merged_model_carries_what_its_base_does
    merge

    %w[config.json tokenizer.json tokenizer_config.json generation_config.json].each do |name|
      assert_path_exists File.join(@out, name)
    end
  end

  def test_an_adapter_that_is_not_a_plain_lora_is_refused_by_name
    config = JSON.parse(File.read(File.join(@adapter, "adapter_config.json")))
    File.write(File.join(@adapter, "adapter_config.json"),
               JSON.generate(config.merge("use_rslora" => true)))

    error = assert_raises(::Torobi::ConfigError) { merge }

    assert_match(/use_rslora/, error.message)
  end

  def test_an_adapter_for_other_linears_than_it_names_is_refused
    TinyModel.write_adapter(@adapter, tensors: @adapter_tensors, on: %w[q_proj])

    assert_raises(::Torobi::ConfigError) { merge }
  end
end
