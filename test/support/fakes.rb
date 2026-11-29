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

# A tokenizer and chat template with the properties the dataset encoder has to be careful about:
# "ab" is one token (so the text up to an "a" does not tokenize as a prefix of the whole) and a
# transcript is written as ChatML.
class FakeText
  MERGED = 1000
  EOS = 0

  attr_accessor :rewrites_earlier_turns

  def encode(texts)
    texts.map do |text|
      ids = []
      chars = text.chars
      until chars.empty?
        char = chars.shift
        if char == "a" && chars.first == "b"
          chars.shift
          ids << MERGED
        else
          ids << char.ord
        end
      end
      ids
    end
  end

  def render(messages, generation_prompt: false)
    text = messages.each_with_index.map do |m, i|
      content = m["content"]
      content += " (edited)" if rewrites_earlier_turns && m["role"] == "assistant" && i < messages.size - 1
      "<|im_start|>#{m["role"]}\n#{content}<|im_end|>\n"
    end.join
    generation_prompt ? "#{text}<|im_start|>assistant\n" : text
  end

  def control_tokens = ["<|im_start|>", "<|im_end|>"]
  def eos_id = EOS
end
