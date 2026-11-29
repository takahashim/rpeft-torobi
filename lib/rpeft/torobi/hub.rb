# frozen_string_literal: true

require "fileutils"
require "json"
require "net/http"
require "pathname"
require "securerandom"
require "uri"

module RPEFT
  module Torobi
    # Downloads a model from the Hugging Face Hub into the cache Python's `huggingface_hub`
    # keeps, in the layout it uses (`blobs/<etag>`, `snapshots/<commit>/<name>` as a link to the
    # blob, `refs/<revision>`), so that Python, and anything else that reads that cache, finds what
    # was fetched, and what Python fetched is not fetched again.
    #
    # Only what loading and tuning a model reads: its config, tokenizer and chat template, and
    # its safetensors. A repository with weights only as pickled `.bin` files is refused: reading
    # one runs code.
    class Hub
      ENDPOINT = "https://huggingface.co"
      FILES = %w[
        config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json
        merges.txt special_tokens_map.json added_tokens.json chat_template.jinja chat_template.json
      ].freeze

      # What a request needs of an HTTP client, so that tests stand one in.
      # `head` does not follow redirects (the Hub answers a file's HEAD with the etag already);
      # `get` follows them, and writes the body to `io`.
      class Client
        Response = Data.define(:status, :headers)

        def head(url, headers = {})
          request(Net::HTTP::Head, url, headers) { |res| Response.new(res.code.to_i, lower(res)) }
        end

        def get(url, headers = {}, io: nil, limit: 5)
          raise ModelLoadError, "too many redirects fetching #{url}" if limit.zero?

          request(Net::HTTP::Get, url, headers) do |res|
            case res
            when Net::HTTPRedirection
              target = URI.join(url, res["location"]).to_s
              # (the token goes to the Hub and nowhere else)
              same = URI(target).host == URI(url).host
              next get(target, same ? headers : headers.except("Authorization"), io:,
limit: limit - 1)
            when Net::HTTPSuccess
              io ? res.read_body { |chunk| io.write(chunk) } : (body = res.body)
              Response.new(res.code.to_i, lower(res).merge("body" => body))
            else
              Response.new(res.code.to_i, lower(res))
            end
          end
        end

        private

        def lower(res) = res.each_header.to_h { |k, v| [k.downcase, v] }

        # (`Net::HTTP#request` with a block returns the response, not the block's value)
        def request(klass, url, headers)
          uri = URI(url)
          result = nil
          Net::HTTP.start(uri.host, uri.port, use_ssl: uri.scheme == "https",
                                              open_timeout: 15, read_timeout: 120) do |http|
            req = klass.new(uri)
            headers.each { |k, v| req[k] = v }
            req["User-Agent"] = "rpeft-torobi"
            http.request(req) { |res| result = yield(res) }
          end
          result
        end
      end

      def initialize(env: ENV, client: Client.new, out: $stderr)
        @env = env
        @client = client
        @out = out
      end

      # Fetches `id` at `revision` into `repo_dir` (the cache's `models--ORG--NAME`) and returns
      # the snapshot directory.
      def download(id, revision, repo_dir)
        info = api(id, revision)
        commit = info.fetch("sha")
        listed = info.fetch("siblings", []).map { |f| f["rfilename"] }
        snapshot = File.join(repo_dir, "snapshots", commit)

        unless listed.include?("config.json")
          raise ModelLoadError, "#{id} has no config.json: it is not a Transformers model"
        end

        (FILES & listed).each { |name| fetch_file(id, commit, name, repo_dir) }
        weight_files(id, commit, listed, snapshot, repo_dir)
        FileUtils.mkdir_p(File.join(repo_dir, "refs"))
        File.write(File.join(repo_dir, "refs", revision), commit)
        snapshot
      end

      private

      def api(id, revision)
        res = @client.get("#{ENDPOINT}/api/models/#{id}/revision/#{revision}", headers)
        refuse(id, res) unless res.status == 200
        JSON.parse(res.headers.fetch("body"))
      rescue JSON::ParserError
        raise ModelLoadError, "the Hub's answer about #{id} is not JSON"
      end

      def weight_files(id, commit, listed, snapshot, repo_dir)
        if listed.include?("model.safetensors.index.json")
          fetch_file(id, commit, "model.safetensors.index.json", repo_dir)
          shards = JSON.parse(File.read(File.join(snapshot, "model.safetensors.index.json")))
                       .fetch("weight_map").values.uniq
          shards.each { |name| fetch_file(id, commit, name, repo_dir) }
          ["model.safetensors.index.json", *shards]
        elsif listed.include?("model.safetensors")
          fetch_file(id, commit, "model.safetensors", repo_dir)
          ["model.safetensors"]
        else
          raise ModelLoadError,
                "#{id} has no safetensors weights (a model held as pickled .bin files is not " \
                "read: loading one runs code)"
        end
      end

      def fetch_file(id, commit, name, repo_dir)
        url = "#{ENDPOINT}/#{id}/resolve/#{commit}/#{name}"
        head = @client.head(url, headers)
        refuse(id, head, name) unless [200, 302, 307].include?(head.status)
        etag = (head.headers["x-linked-etag"] || head.headers["etag"])
               .to_s.delete_prefix("W/").delete('"')
        raise ModelLoadError, "the Hub gave no etag for #{id}/#{name}" if etag.empty?

        blob = File.join(repo_dir, "blobs", etag)
        link = File.join(repo_dir, "snapshots", commit, name)
        FileUtils.mkdir_p([File.dirname(blob), File.dirname(link)])
        download_blob(url, blob, id, name) unless File.file?(blob)
        FileUtils.rm_f(link)
        File.symlink(relative(blob, link), link)
      end

      def download_blob(url, blob, id, name)
        partial = "#{blob}.incomplete-#{SecureRandom.hex(4)}"
        @out&.puts("rpeft-torobi: downloading #{id}/#{name}")
        res = File.open(partial, "wb") { |io| @client.get(url, headers, io:) }
        refuse(id, res, name) unless res.status == 200
        File.rename(partial, blob)
      ensure
        FileUtils.rm_f(partial) if partial
      end

      def relative(target, link)
        Pathname.new(target).relative_path_from(Pathname.new(File.dirname(link))).to_s
      end

      def headers
        token = token_from_env
        token ? { "Authorization" => "Bearer #{token}" } : {}
      end

      def token_from_env
        given = @env["HF_TOKEN"] || @env["HUGGING_FACE_HUB_TOKEN"]
        return given unless given.nil? || given.empty?

        home = @env["HF_HOME"] || File.join(Dir.home, ".cache", "huggingface")
        file = File.join(home, "token")
        File.file?(file) ? File.read(file).strip : nil
      end

      def refuse(id, res, name = nil)
        what = name ? "#{id}/#{name}" : id
        case res.status
        when 401, 403
          raise ModelLoadError, "#{what} needs a token (it is private or gated): set HF_TOKEN"
        when 404
          raise ModelLoadError, "#{what} is not on the Hub"
        else
          raise ModelLoadError, "the Hub answered #{res.status} for #{what}"
        end
      end
    end
  end
end
