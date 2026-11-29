# frozen_string_literal: true

require_relative "test_helper"

class HubTest < Minitest::Test
  Response = RPEFT::Torobi::Hub::Client::Response

  # A Hub that answers from a table: files by name, with the etag each would have.
  class FakeClient
    attr_reader :requests

    def initialize(files:, status: 200, listed: nil)
      @files = files
      @status = status
      @listed = listed || files.keys
      @requests = []
    end

    def head(url, headers = {})
      @requests << [:head, url, headers]
      name = url.split("/resolve/#{COMMIT}/").last
      return Response.new(404, {}) unless @files.key?(name)

      Response.new(302, { "x-linked-etag" => "\"etag-#{name}\"" })
    end

    def get(url, headers = {}, io: nil, **)
      @requests << [:get, url, headers]
      return Response.new(@status, {}) unless @status == 200

      if url.include?("/api/models/")
        body = JSON.generate("sha" => COMMIT, "siblings" => @listed.map do |n|
          { "rfilename" => n }
        end)
        return Response.new(200, { "body" => body })
      end
      io.write(@files.fetch(url.split("/resolve/#{COMMIT}/").last))
      Response.new(200, {})
    end
  end

  COMMIT = "c0ffee"

  def download(client, id: "org/model", env: {})
    repo = File.join(@tmp, "models--org--model")
    snapshot = RPEFT::Torobi::Hub.new(env:, client:, out: nil).download(id, "main", repo)
    [snapshot, repo]
  end

  def files
    { "config.json" => "{}", "tokenizer.json" => "{}", "model.safetensors" => "weights",
      "README.md" => "not fetched" }
  end

  def test_what_a_model_needs_is_fetched_in_the_layout_python_uses
    snapshot, repo = download(FakeClient.new(files:))

    assert_equal File.join(repo, "snapshots", COMMIT), snapshot
    assert_equal COMMIT, File.read(File.join(repo, "refs", "main"))
    assert_equal "weights", File.read(File.join(snapshot, "model.safetensors"))
    assert File.symlink?(File.join(snapshot, "model.safetensors"))
    assert_equal "../../blobs/etag-model.safetensors",
                 File.readlink(File.join(snapshot, "model.safetensors"))
    assert_path_exists File.join(repo, "blobs", "etag-config.json")
    refute_path_exists File.join(snapshot, "README.md"), "only what loading a model reads"
  end

  def test_a_file_already_in_the_cache_is_not_fetched_again
    client = FakeClient.new(files:)
    download(client)
    gets = client.requests.count { |kind, url,| kind == :get && url.include?("/resolve/") }
    download(client)

    assert_equal(gets, client.requests.count do |kind, url,|
      kind == :get && url.include?("/resolve/")
    end)
  end

  def test_shards_come_from_the_index
    index = JSON.generate("weight_map" => { "a" => "model-1.safetensors",
                                            "b" => "model-2.safetensors" })
    sharded = { "config.json" => "{}", "model.safetensors.index.json" => index,
                "model-1.safetensors" => "one", "model-2.safetensors" => "two" }
    snapshot, = download(FakeClient.new(files: sharded))

    assert_equal "one", File.read(File.join(snapshot, "model-1.safetensors"))
    assert_equal "two", File.read(File.join(snapshot, "model-2.safetensors"))
  end

  def test_a_model_held_only_as_pickled_bin_is_refused
    only_bin = { "config.json" => "{}", "pytorch_model.bin" => "pickle" }
    error = assert_raises(RPEFT::ModelLoadError) { download(FakeClient.new(files: only_bin)) }

    assert_match(/no safetensors weights/, error.message)
  end

  def test_the_token_is_sent_and_the_failures_are_named
    client = FakeClient.new(files:)
    download(client, env: { "HF_TOKEN" => "secret" })

    assert(client.requests.all? { |_, _, headers| headers["Authorization"] == "Bearer secret" })
    {
      401 => /needs a token/, 403 => /needs a token/, 404 => /not on the Hub/, 500 => /answered 500/
    }.each do |status, message|
      error = assert_raises(RPEFT::ModelLoadError) { download(FakeClient.new(files:, status:)) }

      assert_match message, error.message
    end
  end

  def test_a_repository_without_a_config_is_not_a_transformers_model
    error = assert_raises(RPEFT::ModelLoadError) do
      download(FakeClient.new(files: { "model.safetensors" => "w" }))
    end

    assert_match(/no config.json/, error.message)
  end
end
