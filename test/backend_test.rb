# frozen_string_literal: true

require_relative "test_helper"

# The backend as rpeft uses it: through rpeft's own classes, so that what is checked is what a
# caller of `RPEFT::LoRA::Adapter#merge` or `Model#generate` gets.
class BackendTest < Minitest::Test
  def setup
    super
    FakeWorker.reset!
    @previous = RPEFT.instance_variable_get(:@backend)
    @generator = RPEFT::Torobi::Generator.new(worker: FakeWorker, merger: FakeMerger.new)
    RPEFT.backend = RPEFT::Backend::Torobi.new(generator: @generator)
  end

  def teardown
    @generator.close
    RPEFT.backend = @previous
    super
  end

  def test_it_reports_a_device_rpeft_knows
    assert_includes RPEFT::DEVICES.map(&:to_s), RPEFT::Backend::Torobi.new.detect_device({})["device"]
  end

  def test_the_environment_check_is_ok_without_python
    RPEFT::Torobi::Compat.apply!
    report = RPEFT.check

    assert_equal "ok", report["status"]
    assert_equal %w[opokay torobi], report["libraries"].keys.sort
  end

  def test_a_missing_opokay_makes_the_check_degraded
    RPEFT::Torobi::Compat.apply!
    backend = RPEFT::Backend::Torobi.new
    diagnostics = RPEFT::Torobi::Diagnostics.report(bin: File.join(@tmp, "no-such-binary"))
    backend.define_singleton_method(:diagnostics) { diagnostics }

    assert_equal "degraded", RPEFT::Diagnosis.new(backend:).report["status"]
  end

  def test_a_model_that_is_not_there_is_a_model_load_error
    error = assert_raises(RPEFT::ModelLoadError) do
      RPEFT::Backend::Torobi.new.train_lora("base_model" => File.join(@tmp, "nowhere"),
                                            "dataset_path" => "x", "dataset_format" => "text")
    end

    assert_match(/neither a directory nor a Hugging Face model id/, error.message)
  end

  def test_generate_goes_through_rpeft_s_model
    skip "needs a model directory" unless defined?(RPEFT::Model)
    dir = File.join(@tmp, "model")
    FileUtils.mkdir_p(dir)

    model = RPEFT::Model.new(path: dir)

    assert_equal "a reply", model.generate("hello", max_new_tokens: 4, device: :cpu)
    assert_equal "a reply",
                 model.chat([{ role: "user", content: "hi" }], max_new_tokens: 4, device: :cpu)
  end

  # `Adapter#merge` is rpeft's own code: it prepares the directory, calls the backend, writes the
  # metadata and returns a Model. What the backend adds is the merged weights.
  def test_an_adapter_is_merged_through_rpeft
    skip "torobi's extension is not compiled" unless defined?(::Torobi::Session)
    RPEFT.backend = RPEFT::Backend::Torobi.new
    base = TinyModel.write_model(File.join(@tmp, "base"))
    adapter_dir = TinyModel.write_adapter(File.join(@tmp, "adapter"))
    adapter = RPEFT::LoRA::Adapter.load(adapter_dir, base_model: base)

    model = adapter.merge(output_dir: File.join(@tmp, "merged"))

    assert_equal File.join(@tmp, "merged"), model.path
    assert_equal base, model.base_model
    assert_path_exists File.join(model.path, "model.safetensors")
    assert_path_exists File.join(model.path, RPEFT::Model::METADATA_FILE)
    assert_equal "merged_model",
                 JSON.parse(File.read(File.join(model.path, "rpeft_metadata.json")))["kind"]
  end

  def test_an_adapter_torobi_cannot_read_is_a_merge_error
    skip "torobi's extension is not compiled" unless defined?(::Torobi::Session)
    RPEFT.backend = RPEFT::Backend::Torobi.new
    base = TinyModel.write_model(File.join(@tmp, "base"))
    adapter_dir = TinyModel.write_adapter(File.join(@tmp, "adapter"))
    config = JSON.parse(File.read(File.join(adapter_dir, "adapter_config.json")))
    File.write(File.join(adapter_dir, "adapter_config.json"),
               JSON.generate(config.merge("use_dora" => true)))

    error = assert_raises(RPEFT::MergeError) do
      RPEFT::LoRA::Adapter.load(adapter_dir,
                                base_model: base).merge(output_dir: File.join(@tmp, "merged"))
    end

    assert_match(/use_dora/, error.message)
    refute_path_exists File.join(@tmp, "merged", "model.safetensors"), "nothing half-merged is left"
  end
end
