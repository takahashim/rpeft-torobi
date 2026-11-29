# frozen_string_literal: true

require_relative "test_helper"

class ModelSourceTest < Minitest::Test
  Source = RPEFT::Torobi::ModelSource

  def env = { "HF_HUB_CACHE" => File.join(@tmp, "hub") }

  # What huggingface_hub leaves for a model: refs/main names a commit, and the commit's
  # snapshot holds the files.
  def cache_model(id, commit: "abc123", files: %w[config.json model.safetensors])
    repo = File.join(env["HF_HUB_CACHE"], "models--#{id.gsub("/", "--")}")
    snapshot = File.join(repo, "snapshots", commit)
    FileUtils.mkdir_p([File.join(repo, "refs"), snapshot])
    File.write(File.join(repo, "refs", "main"), commit)
    files.each { |name| File.write(File.join(snapshot, name), "{}") }
    snapshot
  end

  def test_a_directory_is_itself
    dir = File.join(@tmp, "model")
    FileUtils.mkdir_p(dir)

    assert_equal File.realpath(dir), File.realpath(Source.resolve(dir, env:))
  end

  def test_an_id_is_found_in_the_cache_python_keeps
    snapshot = cache_model("Qwen/Qwen2.5-0.5B")

    assert_equal snapshot, Source.resolve("Qwen/Qwen2.5-0.5B", env:)
  end

  def test_the_cache_follows_hf_home_and_the_xdg_directory
    assert_equal "/x/hub", Source.cache_dir("HF_HOME" => "/x")
    assert_equal "/y/huggingface/hub", Source.cache_dir("XDG_CACHE_HOME" => "/y")
    assert_equal "/z", Source.cache_dir("HF_HUB_CACHE" => "/z", "HF_HOME" => "/x")
    assert_equal File.join(Dir.home, ".cache", "huggingface", "hub"), Source.cache_dir({})
  end

  def test_a_snapshot_without_weights_is_not_a_model
    cache_model("a/b", files: %w[config.json])
    hub = Object.new
    def hub.download(*) = "downloaded"

    assert_equal "downloaded", Source.resolve("a/b", env:, hub:)
  end

  def test_shards_count_when_the_index_names_files_that_are_there
    snapshot = cache_model("a/sharded", files: %w[config.json model-00001-of-00002.safetensors])
    index = { "weight_map" => { "w" => "model-00001-of-00002.safetensors",
                                "v" => "model-00002-of-00002.safetensors" } }
    File.write(File.join(snapshot, "model.safetensors.index.json"), JSON.generate(index))
    hub = Object.new
    def hub.download(*) = "downloaded"

    assert_equal "downloaded", Source.resolve("a/sharded", env:, hub:), "a shard is missing"
    File.write(File.join(snapshot, "model-00002-of-00002.safetensors"), "{}")

    assert_equal snapshot, Source.resolve("a/sharded", env:, hub:)
  end

  def test_offline_does_not_download
    error = assert_raises(RPEFT::ModelLoadError) do
      Source.resolve("a/missing", env: env.merge("HF_HUB_OFFLINE" => "1"))
    end

    assert_match(/not in the cache/, error.message)
  end

  def test_what_is_neither_a_directory_nor_an_id_is_refused
    assert_raises(RPEFT::ModelLoadError) { Source.resolve("not a model!", env:) }
    assert_raises(RPEFT::ModelLoadError) { Source.resolve("a/b/c", env:) }
  end
end
