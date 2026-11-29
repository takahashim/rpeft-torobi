# frozen_string_literal: true

require "fileutils"
require "json"

module RPEFT
  module Torobi
    # Where a model is: the directory rpeft was given, or a Hugging Face id found in the cache
    # Python's huggingface_hub keeps (and so already holds any model downloaded the usual way),
    # or fetched into it.
    #
    # rpeft looks a name up as a local directory first, as Transformers does, so this does too.
    #
    #   ModelSource.resolve("Qwen/Qwen2.5-0.5B")  # => ".../snapshots/<commit>"
    class ModelSource
      ID = %r{\A[\w.-]+(?:/[\w.-]+)?\z}
      # A model is safetensors here: PyTorch's pickled `.bin` runs code when it is read.
      WEIGHTS = "model.safetensors"
      INDEX = "model.safetensors.index.json"

      class << self
        def resolve(model, env: ENV, hub: nil)
          model = model.to_s
          return File.expand_path(model) if File.directory?(model)

          unless ID.match?(model)
            raise ModelLoadError,
                  "#{model.inspect} is neither a directory nor a Hugging Face model id"
          end

          source = new(model, env:, hub:)
          source.cached || source.fetch
        end
      end

      def initialize(id, env: ENV, hub: nil, revision: "main")
        @id = id
        @env = env
        @revision = revision
        @hub = hub
      end

      # The cache's directory for a model: where `huggingface_hub` puts it.
      def self.cache_dir(env = ENV)
        explicit = env["HF_HUB_CACHE"] || env["HUGGINGFACE_HUB_CACHE"]
        return explicit if explicit && !explicit.empty?

        home = env["HF_HOME"]
        return File.join(home, "hub") if home && !home.empty?

        base = env["XDG_CACHE_HOME"]
        base = File.join(Dir.home, ".cache") if base.nil? || base.empty?
        File.join(base, "huggingface", "hub")
      end

      def repo_dir = File.join(self.class.cache_dir(@env), "models--#{@id.gsub("/", "--")}")

      # The snapshot already in the cache, or nil. The commit `refs/<revision>` names, and when
      # there is no such ref, the newest snapshot that holds a whole model.
      def cached
        ref = File.join(repo_dir, "refs", @revision)
        snapshots = File.join(repo_dir, "snapshots")
        return nil unless File.directory?(snapshots)

        named = File.file?(ref) ? File.join(snapshots, File.read(ref).strip) : nil
        candidates = [named].compact + Dir.children(snapshots).map { |c| File.join(snapshots, c) }
                                          .sort_by { |d| -File.mtime(d).to_f }
        candidates.find { |dir| complete?(dir) }
      end

      # Downloads the model into the cache and returns its snapshot directory.
      def fetch
        if truthy?(@env["HF_HUB_OFFLINE"]) || truthy?(@env["TRANSFORMERS_OFFLINE"])
          raise ModelLoadError, "#{@id} is not in the cache (#{repo_dir}) and offline mode is on"
        end

        (@hub || Hub.new(env: @env)).download(@id, @revision, repo_dir)
      end

      private

      def truthy?(value) = %w[1 true yes on].include?(value.to_s.downcase)

      # A model whose config is there and whose weights are there as one file or as the shards
      # an index names.
      def complete?(dir)
        return false unless File.file?(File.join(dir, "config.json"))
        return true if File.file?(File.join(dir, WEIGHTS))

        index = File.join(dir, INDEX)
        return false unless File.file?(index)

        shards = JSON.parse(File.read(index)).fetch("weight_map").values.uniq
        shards.all? { |name| File.exist?(File.join(dir, name)) }
      rescue JSON::ParserError, KeyError, SystemCallError
        false
      end
    end
  end
end
