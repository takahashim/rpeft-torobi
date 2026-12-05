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
  def base_tensors(seed: 1, graph_config: llama_config)
    rng = Random.new(seed)
    graph = ::Torobi::Models::Llama.causal_lm(graph_config, seq: 4)
    graph.parameters.to_h do |spec|
      [spec.path, { shape: spec.shape,
                    data: Array.new(spec.shape.reduce(1, :*)) { rng.rand(-0.3..0.3) } }]
    end
  end

  # An adapter on q_proj and v_proj: { "model.layers.0.self_attn.q_proj.lora_A.weight" => tensor }
  def adapter_tensors(seed: 2, on: %w[q_proj v_proj], rank: RANK, graph_config: llama_config)
    rng = Random.new(seed)
    adapter = ::Torobi::LoRA.new(rank:, alpha: ALPHA, on:)
    graph = ::Torobi::Models::Llama.causal_lm(graph_config, seq: 4, adapter:)
    graph.parameters.select { |spec| adapter.adapted?(spec.path) }.to_h do |spec|
      [spec.path, { shape: spec.shape,
                    data: Array.new(spec.shape.reduce(1, :*)) { rng.rand(-0.5..0.5) } }]
    end
  end

  # --- a Llama 3 model: no biases, the embeddings tied, its own tokenizer and template ---

  LLAMA_SPECIAL = ["<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>",
                   "<|end_header_id|>", "<|eot_id|>"].freeze

  def begin_of_text_id = vocab.size
  def eot_id = vocab.size + 4
  def llama_vocab_size = vocab.size + LLAMA_SPECIAL.size + 4

  # Llama 3.2's shape of config: no bias keys (its projections have none), the rope of the
  # 3.x models, and the embeddings tied, as the 1B and 3B checkpoints tie them.
  def llama_family_config
    { "architectures" => ["LlamaForCausalLM"], "model_type" => "llama",
      "num_hidden_layers" => LAYERS, "max_position_embeddings" => 256,
      "hidden_size" => HIDDEN, "intermediate_size" => FFN, "num_attention_heads" => HEADS,
      "num_key_value_heads" => KV_HEADS, "rms_norm_eps" => 1e-5, "rope_theta" => 500_000.0,
      "vocab_size" => llama_vocab_size, "tie_word_embeddings" => true,
      "bos_token_id" => begin_of_text_id, "eos_token_id" => eot_id }
  end

  def llama_family_graph = ::Torobi::Models::Llama.from_hash(llama_family_config)

  def llama_base_tensors(seed: 1) = base_tensors(seed:, graph_config: llama_family_graph)

  def llama_adapter_tensors(seed: 2, on: %w[q_proj v_proj], rank: RANK)
    adapter_tensors(seed:, on:, rank:, graph_config: llama_family_graph)
  end

  def write_llama_model(dir, tensors: llama_base_tensors)
    FileUtils.mkdir_p(dir)
    File.write(File.join(dir, "config.json"), JSON.generate(llama_family_config))
    # (what a Llama 3 instruct model lists: the end of text and the end of a turn)
    File.write(File.join(dir, "generation_config.json"),
               JSON.generate("bos_token_id" => begin_of_text_id,
                             "eos_token_id" => [vocab.size + 1, eot_id]))
    write_llama_tokenizer(dir)
    write_safetensors(File.join(dir, "model.safetensors"), tensors)
    dir
  end

  # Llama 3's template, less the date and tool turns.
  LLAMA_TEMPLATE = "{{ '<|begin_of_text|>' }}{% for message in messages %}" \
                   "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + " \
                   "message['content'] + '<|eot_id|>' }}{% endfor %}" \
                   "{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}{% endif %}"

  LLAMA_SPLIT = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?" \
                "[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"

  def write_llama_tokenizer(dir)
    added = LLAMA_SPECIAL.each_with_index.map do |content, i|
      { "id" => vocab.size + i, "content" => content, "special" => true }
    end
    pre_tokenizers = [
      { "type" => "Split", "pattern" => { "Regex" => LLAMA_SPLIT },
        "behavior" => "Isolated", "invert" => false },
      { "type" => "ByteLevel", "add_prefix_space" => false }
    ]
    tokenizer = {
      "model" => { "type" => "BPE", "vocab" => vocab, "merges" => ["h e"] },
      "pre_tokenizer" => { "type" => "Sequence", "pretokenizers" => pre_tokenizers },
      "post_processor" => { "type" => "TemplateProcessing",
                            "single" => [{ "SpecialToken" => { "id" => "<|begin_of_text|>",
                                                                "type_id" => 0 } },
                                         { "Sequence" => { "sequence" => [{ "Variable" => { "name" => "A" } }] } }],
                            "special_tokens" => { "<|begin_of_text|>" => { "id" => "<|begin_of_text|>",
                                                                           "ids" => [begin_of_text_id],
                                                                           "tokens" => ["<|begin_of_text|>"] } } },
      "added_tokens" => added
    }
    config = { "bos_token" => "<|begin_of_text|>", "eos_token" => "<|end_of_text|>",
               "add_bos_token" => true, "chat_template" => LLAMA_TEMPLATE }
    File.write(File.join(dir, "tokenizer.json"), JSON.generate(tokenizer))
    File.write(File.join(dir, "tokenizer_config.json"), JSON.generate(config))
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

  # The format itself is torobi's (`Torobi::ModelFiles`, torobi 0.1.2 and later); what is a
  # test's own is only that its tensors are F32 floats in arrays.
  def write_safetensors(path, tensors)
    entries = tensors.to_h { |name, t| [name, ["F32", t[:shape], t[:data].pack("e*")]] }
    Torobi::ModelFiles::Safetensors.write(path, entries)
  end

  # F32, BF16 and F16, as floats.
  def read_safetensors(path)
    Torobi::ModelFiles::Safetensors.read(path).to_h do |name, (dtype, shape, raw)|
      data =
        case dtype
        when "BF16" then raw.unpack("S<*").map { |bits| [bits << 16].pack("L<").unpack1("e") }
        when "F16" then raw.unpack("S<*").map { |bits| half(bits) }
        else raw.unpack("e*")
        end
      [name, { shape:, dtype:, data: }]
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
