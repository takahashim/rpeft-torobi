# frozen_string_literal: true

# A Qwen2 model small enough to be written for each test: the files a checkpoint is, with
# random weights, a tokenizer that holds every byte (so any text encodes), and the config.
module TinyModel
  HIDDEN = 32
  HEADS = 4
  KV_HEADS = 2
  FFN = 64
  LAYERS = 2
  RANK = 2
  ALPHA = 4.0
  SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"].freeze

  module_function

  # GPT-2's table from bytes to printable characters, which a byte-level BPE vocabulary uses.
  def byte_chars
    printable = [*33..126, *161..172, *174..255]
    extra = 0
    (0..255).to_h do |b|
      next [b, [b].pack("U")] if printable.include?(b)

      extra += 1
      [b, [255 + extra].pack("U")]
    end
  end

  def vocab
    @vocab ||= begin
      tokens = byte_chars.values + ["he"]
      tokens.each_with_index.to_h
    end
  end

  def vocab_size = vocab.size + SPECIAL.size + 4

  def config
    { "architectures" => ["Qwen2ForCausalLM"], "model_type" => "qwen2",
      "num_hidden_layers" => LAYERS, "max_position_embeddings" => 256,
      "hidden_size" => HIDDEN, "intermediate_size" => FFN, "num_attention_heads" => HEADS,
      "num_key_value_heads" => KV_HEADS, "rms_norm_eps" => 1e-6, "rope_theta" => 10_000.0,
      "vocab_size" => vocab_size, "tie_word_embeddings" => true,
      "bos_token_id" => vocab.size, "eos_token_id" => vocab.size }
  end

  def llama_config = ::Torobi::Models::Llama.from_hash(config)

  # The base weights as torobi names them, which is as the checkpoint does.
  def base_tensors(seed: 1)
    rng = Random.new(seed)
    graph = ::Torobi::Models::Llama.causal_lm(llama_config, seq: 4)
    graph.parameters.to_h do |spec|
      [spec.path, { shape: spec.shape,
                    data: Array.new(spec.shape.reduce(1, :*)) { rng.rand(-0.3..0.3) } }]
    end
  end

  # An adapter on q_proj and v_proj: { "model.layers.0.self_attn.q_proj.lora_A.weight" => tensor }
  def adapter_tensors(seed: 2, on: %w[q_proj v_proj], rank: RANK)
    rng = Random.new(seed)
    adapter = ::Torobi::LoRA.new(rank:, alpha: ALPHA, on:)
    graph = ::Torobi::Models::Llama.causal_lm(llama_config, seq: 4, adapter:)
    graph.parameters.select { |spec| adapter.adapted?(spec.path) }.to_h do |spec|
      [spec.path, { shape: spec.shape,
                    data: Array.new(spec.shape.reduce(1, :*)) { rng.rand(-0.5..0.5) } }]
    end
  end

  def write_model(dir, tensors: base_tensors)
    FileUtils.mkdir_p(dir)
    File.write(File.join(dir, "config.json"), JSON.generate(config))
    # (what an instruct model lists: the end of a turn and the end of text)
    File.write(File.join(dir, "generation_config.json"),
               JSON.generate("eos_token_id" => [vocab.size + 2, vocab.size]))
    write_tokenizer(dir)
    write_safetensors(File.join(dir, "model.safetensors"), tensors)
    dir
  end

  # ChatML, as Qwen2 writes it, less its default system turn.
  CHAT_TEMPLATE = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + " \
                  "message['content'] + '<|im_end|>' + '\\n' }}{% endfor %}" \
                  "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"

  QWEN2_SPLIT = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?" \
                "[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"

  def write_tokenizer(dir)
    added = SPECIAL.each_with_index.map do |content, i|
      { "id" => vocab.size + i, "content" => content, "special" => true }
    end
    pre_tokenizers = [
      { "type" => "Split", "pattern" => { "Regex" => QWEN2_SPLIT },
        "behavior" => "Isolated", "invert" => false },
      { "type" => "ByteLevel", "add_prefix_space" => false }
    ]
    tokenizer = {
      "model" => { "type" => "BPE", "vocab" => vocab, "merges" => ["h e"] },
      "pre_tokenizer" => { "type" => "Sequence", "pretokenizers" => pre_tokenizers },
      "post_processor" => { "type" => "ByteLevel" },
      "added_tokens" => added
    }
    config = { "eos_token" => "<|endoftext|>", "pad_token" => "<|endoftext|>",
               "chat_template" => CHAT_TEMPLATE }
    File.write(File.join(dir, "tokenizer.json"), JSON.generate(tokenizer))
    File.write(File.join(dir, "tokenizer_config.json"), JSON.generate(config))
  end

  # An adapter as PEFT writes one: the config and the matrices under `base_model.model.`.
  def write_adapter(dir, tensors: adapter_tensors, on: %w[q_proj v_proj], rank: RANK, base: nil)
    FileUtils.mkdir_p(dir)
    config = { "peft_type" => "LORA", "r" => rank, "lora_alpha" => ALPHA, "lora_dropout" => 0.0,
               "target_modules" => on, "base_model_name_or_path" => base, "bias" => "none" }
    File.write(File.join(dir, "adapter_config.json"), JSON.generate(config))
    named = tensors.transform_keys { |path| "base_model.model.#{path}" }
    write_safetensors(File.join(dir, "adapter_model.safetensors"), named)
    dir
  end

  def write_safetensors(path, tensors)
    offset = 0
    header = tensors.to_h do |name, t|
      bytes = t[:data].size * 4
      entry = { "dtype" => "F32", "shape" => t[:shape], "data_offsets" => [offset, offset + bytes] }
      offset += bytes
      [name, entry]
    end
    json = JSON.generate(header)
    json += " " * ((8 - (json.bytesize % 8)) % 8)
    File.binwrite(path, [json.bytesize].pack("Q<") + json + tensors.values.map { |t|
      t[:data].pack("e*")
    }.join)
  end

  # F32, BF16 and F16, as floats.
  def read_safetensors(path)
    File.open(path, "rb") do |io|
      header = JSON.parse(io.read(io.read(8).unpack1("Q<")))
      base = io.pos
      header.except("__metadata__").to_h do |name, e|
        a, b = e["data_offsets"]
        io.seek(base + a)
        raw = io.read(b - a)
        data =
          case e["dtype"]
          when "BF16" then raw.unpack("S<*").map { |bits| [bits << 16].pack("L<").unpack1("e") }
          when "F16" then raw.unpack("e*") && raw.unpack("S<*").map { |bits| half(bits) }
          else raw.unpack("e*")
          end
        [name, { shape: e["shape"], dtype: e["dtype"], data: }]
      end
    end
  end

  def half(bits)
    sign = bits[15].zero? ? 1.0 : -1.0
    exponent = (bits >> 10) & 0x1f
    fraction = bits & 0x3ff
    return sign * fraction * (2.0**-24) if exponent.zero?

    sign * (1 + (fraction / 1024.0)) * (2.0**(exponent - 15))
  end
end
