# frozen_string_literal: true

# An opokay worker that answers from a script, and records what it was asked.
class FakeWorker
  Result = Struct.new(:text, :output_tokens)

  class << self
    attr_accessor :opened, :tokens_per_prompt

    def reset!
      @opened = []
      @tokens_per_prompt = 10
    end

    def open(dir, *args, **)
      worker = new(dir, args)
      @opened << worker
      worker
    end
  end

  attr_reader :dir, :args, :loads, :requests

  def initialize(dir, args)
    @dir = dir
    @args = args
    @loads = []
    @requests = []
    @closed = false
  end

  def closed? = @closed
  def count(texts) = texts.map { self.class.tokens_per_prompt }
  def render(_messages) = { "text" => "rendered", "tokens" => self.class.tokens_per_prompt }

  def load(kv_tokens:, slots:)
    @loads << { kv_tokens:, slots: }
  end

  def generate(**request)
    @requests << request
    Result.new("a reply", 3)
  end

  def close = @closed = true
end

# A merger that records what it was asked to merge, and writes a marker.
class FakeMerger
  attr_reader :merged

  def initialize = @merged = []

  def merge(base_dir:, adapter_dir:, output_dir:)
    @merged << { base_dir:, adapter_dir:, output_dir: }
    File.write(File.join(output_dir, "merged"), "yes")
    "float32"
  end
end
