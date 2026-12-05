# frozen_string_literal: true

require_relative "test_helper"

# `train_lora` on a model small enough to write for the test, with the real torobi and the real
# opokay worker (it tokenizes). Each run takes a second or less.
class TrainerTest < Minitest::Test
  def setup
    super
    skip "torobi's extension is not compiled" unless defined?(::Torobi::Session)
    skip "no opokay binary" unless File.executable?(Opokay::Worker.bin)
    @base = TinyModel.write_model(File.join(@tmp, "base"))
    @out = File.join(@tmp, "adapter")
    @data = File.join(@tmp, "train.jsonl")
    File.write(@data, (1..12).map do |i|
      JSON.generate("text" => "the quick fox #{i % 3} jumps")
    end.join("\n"))
  end

  def config(**overrides)
    { "base_model" => @base, "dataset_path" => @data, "dataset_format" => "text", "output_dir" => @out,
      "text_field" => "text", "device" => "mps", "max_length" => 64, "epochs" => 2, "batch_size" => 4,
      "learning_rate" => 2e-2, "train_on_prompt" => false, "logging_steps" => 2, "seed" => 42,
      "trust_remote_code" => false, "save_strategy" => "no", "resume_from_checkpoint" => false,
      "lora" => { "r" => 2, "alpha" => 4, "dropout" => 0.0, "target_modules" => nil } }
      .merge(overrides.transform_keys(&:to_s))
  end

  def train(**overrides, &)
    FileUtils.mkdir_p(@out)
    RPEFT::Backend::Torobi.new.train_lora(config(**overrides), &)
  end

  def adapter_tensors(dir = @out) = ::Torobi::AdapterFile.read(dir).tensors

  # `initial_adapter` (script/parity's, not rpeft's): the run starts from that adapter, not from
  # the one torobi draws. At a rate of 1e-12 an Adam step moves an entry by about that.
  def test_a_run_starts_from_the_initial_adapter_it_is_given
    start = TinyModel.write_adapter(File.join(@tmp, "start"), rank: 2)
    train(initial_adapter: start, learning_rate: 1e-12, epochs: 1)
    given = adapter_tensors(start)
    trained = adapter_tensors

    assert_equal given.keys.sort, trained.keys.sort
    given.each do |name, tensor|
      tensor.to_a.flatten.zip(trained.fetch(name).to_a.flatten).each do |want, got|
        assert_in_delta want, got, 1e-9, name
      end
    end
    drawn = File.join(@tmp, "drawn")
    train(output_dir: drawn, learning_rate: 1e-12, epochs: 1)

    refute_equal given.values.first.to_a, adapter_tensors(drawn)[given.keys.first].to_a,
                 "without it, torobi draws A"
  end

  def test_the_result_is_what_rpeft_reads
    result = train

    assert_equal @out, result["adapter_path"]
    assert_equal 6, result["steps"], "3 batches of 4 in each of 2 epochs"
    assert_equal 12, result["num_examples"]
    assert_equal 0, result["skipped_examples"]
    assert_kind_of Float, result["final_loss"]
    assert_nil result["eval_loss"]
    assert_equal %w[q_proj v_proj], result.dig("effective_config", "lora", "target_modules")
    assert_equal "mps", result["device"]
    assert_operator result["trainable_params"], :>, 0
    assert_operator result["total_params"], :>, result["trainable_params"]
  end

  def test_the_adapter_is_written_as_peft_reads_it_and_merges
    train
    file = ::Torobi::AdapterFile.read(@out)

    assert_equal 2, file.lora.rank
    assert_in_delta(4.0, file.lora.alpha)
    assert_equal %w[q_proj v_proj], file.lora.on.sort
    assert_equal 8, file.tensors.size, "A and B for q and v in each of two layers"
    assert_equal "Qwen/x", ::Torobi::AdapterFile.read(train_with_base_name).base
    merged = File.join(@tmp, "merged")
    RPEFT::Torobi::Merger.new.merge(base_dir: @base, adapter_dir: @out, output_dir: merged)

    assert_path_exists File.join(merged, "model.safetensors")
  end

  def train_with_base_name
    train(base_model: @base)
    # the adapter records the name rpeft gave, which is what a later merge looks the base up by
    File.write(File.join(@out, "adapter_config.json"),
               JSON.generate(JSON.parse(File.read(File.join(@out, "adapter_config.json")))
                                 .merge("base_model_name_or_path" => "Qwen/x")))
    @out
  end

  def test_the_log_lines_are_the_trainers_with_the_rate_each_step_was_made_at
    seen = []
    result = train { |entry| seen << entry }

    assert_equal([2, 4, 6], seen.map { |e| e["step"] })
    assert_equal [6], seen.map { |e| e["total_steps"] }.uniq
    assert_equal([2 / 3.0, 4 / 3.0, 2.0], seen.map { |e| e["epoch"] })
    assert_equal(%w[epoch learning_rate loss step total_steps], seen.first.keys.sort)
    rates = seen.map { |e| e["learning_rate"] }

    # (step 2 was made at the rate after one step of the line to zero, step 6 at the last one)
    assert_in_delta 2e-2 * (6 - 1) / 6, rates[0], 1e-12, "peak * (total - (step - 1)) / total"
    assert_in_delta 2e-2 / 6, rates.last, 1e-12
    assert_equal(seen.map { |e| e["loss"] }.map { |l| l.round(4) }, seen.map { |e| e["loss"] })
    assert_equal seen.map { |e| e.except("total_steps") }, result["history"]
  end

  def test_the_loss_falls
    seen = []
    train(epochs: 8) { |entry| seen << entry["loss"] }

    assert_operator seen.last, :<, seen.first
  end

  def test_an_evaluation_ends_each_epoch
    File.write(File.join(@tmp, "eval.jsonl"), (1..5).map do |i|
      JSON.generate("text" => "the quick fox #{i}")
    end.join("\n"))
    seen = []
    result = train(eval_dataset_path: File.join(@tmp, "eval.jsonl"),
                   eval_dataset_format: "text") do |entry|
      seen << entry
    end
    evals = seen.select { |e| e.key?("eval_loss") }

    assert_equal([3, 6], evals.map { |e| e["step"] })
    assert_equal([1.0, 2.0], evals.map { |e| e["epoch"] })
    assert_equal evals.last["eval_loss"], result["eval_loss"]
    assert_equal 0, result["eval_skipped_examples"]
  end

  def test_what_the_block_raises_ends_the_run_and_no_adapter_is_saved
    error = assert_raises(RuntimeError) { train { |_| raise "stop here" } }

    assert_equal "stop here", error.message
    refute_path_exists File.join(@out, "adapter_model.safetensors")
  end

  def test_parts_of_a_batch_give_the_gradient_of_the_batch
    train
    whole = adapter_tensors
    FileUtils.rm_rf(@out)
    train(part_tokens: 1)
    parts = adapter_tensors

    assert_equal whole.keys.sort, parts.keys.sort
    worst = whole.keys.map do |name|
      whole[name].to_a.zip(parts[name].to_a).map { |a, b| (a - b).abs }.max
    end.max

    assert_operator worst, :<, 1e-4, "an example at a time against all four: #{worst}"
  end

  def test_a_run_resumed_from_a_checkpoint_ends_where_a_continuous_one_does
    train(save_strategy: "no")
    continuous = adapter_tensors
    FileUtils.rm_rf(@out)

    stopped = assert_raises(RuntimeError) do
      train(save_strategy: "epoch") { |entry| raise "interrupted" if entry["step"] == 4 }
    end

    assert_equal "interrupted", stopped.message
    assert_equal 1, Dir.glob(File.join(@out, ".trainer", "checkpoint-*")).size, "after epoch one"
    seen = []
    result = train(save_strategy: "epoch", resume_from_checkpoint: true) do |entry|
      seen << entry["step"]
    end

    assert_equal [4, 6], seen, "only the second epoch is trained"
    assert_equal 6, result["steps"]
    assert_equal [2, 4, 6], result["history"].map { |e| e["step"] }, "the first epoch's log is kept"
    resumed = adapter_tensors
    worst = continuous.keys.map do |n|
      continuous[n].to_a.zip(resumed[n].to_a).map do |a, b|
        (a - b).abs
      end.max
    end.max

    assert_operator worst, :<, 1e-5,
                    "the resumed adapter differs from the continuous one by #{worst}"
    refute_path_exists File.join(@out, ".trainer"), "checkpoints go once the adapter is saved"
  end

  def test_resuming_with_no_checkpoint_starts_from_the_beginning
    assert_equal 6, train(resume_from_checkpoint: true)["steps"]
  end

  def test_prompt_and_completion_data
    path = File.join(@tmp, "completion.jsonl")
    File.write(path, (1..8).map do |i|
      JSON.generate("prompt" => "q#{i}:", "completion" => "a#{i}")
    end.join("\n"))

    result = train(dataset_path: path, dataset_format: "completion")

    assert_equal 8, result["num_examples"]
  end

  def test_chat_data_on_a_model_that_stops_at_the_end_of_a_turn
    path = File.join(@tmp, "chat.jsonl")
    File.write(path, (1..8).map do |i|
      JSON.generate("messages" => [{ "role" => "user", "content" => "q#{i}" },
                                   { "role" => "assistant", "content" => "a#{i}" }])
    end.join("\n"))

    assert_equal 8, train(dataset_path: path, dataset_format: "messages")["num_examples"]
  end

  def chat_data(path = File.join(@tmp, "chat.jsonl"))
    File.write(path, (1..8).map do |i|
      JSON.generate("messages" => [{ "role" => "user", "content" => "q#{i}" },
                                   { "role" => "assistant", "content" => "a#{i}" }])
    end.join("\n"))
    path
  end

  def base_that_never_ends_a_turn
    File.write(File.join(@base, "generation_config.json"),
               JSON.generate("eos_token_id" => TinyModel.vocab.size))
  end

  def im_end = TinyModel.vocab.size + 2

  # What rpeft's Python backend does for such a model (PEFT's `trainable_token_indices`): the row
  # of the token that ends a turn is trained with the adapter, or the model would never write it.
  def test_chat_data_on_a_base_model_that_never_ends_a_turn_trains_the_row_of_the_end_of_turn
    base_that_never_ends_a_turn
    result = train(dataset_path: chat_data, dataset_format: "messages")
    file = ::Torobi::AdapterFile.read(@out)

    assert_equal [im_end], file.lora.tokens
    assert_equal [im_end],
                 JSON.parse(File.read(File.join(@out, "adapter_config.json")))["trainable_token_indices"]
    assert_includes file.tensors.keys, "model.embed_tokens.trainable_tokens_delta"
    assert_operator result["trainable_params"], :>, TinyModel::HIDDEN, "the row is trained as well"
  end

  def test_an_instruct_model_trains_no_row
    train(dataset_path: chat_data, dataset_format: "messages")

    assert_empty ::Torobi::AdapterFile.read(@out).lora.tokens
    refute_includes ::Torobi::AdapterFile.read(@out).tensors.keys, "model.embed_tokens.trainable_tokens_delta"
  end

  def test_text_data_trains_no_row_whatever_the_model
    base_that_never_ends_a_turn
    train

    assert_empty ::Torobi::AdapterFile.read(@out).lora.tokens
  end

  def test_the_row_is_in_the_merged_model_and_the_model_now_stops_at_the_end_of_a_turn
    base_that_never_ends_a_turn
    train(dataset_path: chat_data, dataset_format: "messages", learning_rate: 5e-2)
    merged = File.join(@tmp, "merged")
    RPEFT::Torobi::Merger.new.merge(base_dir: @base, adapter_dir: @out, output_dir: merged)

    assert_equal [im_end, TinyModel.vocab.size],
                 JSON.parse(File.read(File.join(merged, "generation_config.json")))["eos_token_id"]
    base = TinyModel.read_safetensors(File.join(@base,
                                                "model.safetensors"))["model.embed_tokens.weight"][:data]
    after = TinyModel.read_safetensors(File.join(merged,
                                                 "model.safetensors"))["model.embed_tokens.weight"][:data]
    dim = TinyModel::HIDDEN

    refute_equal base[im_end * dim, dim], after[im_end * dim, dim], "the row moved"
    assert_equal base[0, im_end * dim], after[0, im_end * dim], "the rows before it did not"
    assert_equal base[((im_end + 1) * dim)..], after[((im_end + 1) * dim)..], "nor the ones after"
  end

  def test_targets_that_are_the_embeddings_cannot_also_have_the_row_trained
    base_that_never_ends_a_turn
    lora = { "r" => 2, "alpha" => 4, "dropout" => 0.0, "target_modules" => %w[q_proj embed_tokens] }
    error = assert_raises(RPEFT::ConfigurationError) do
      train(dataset_path: chat_data, dataset_format: "messages", lora:)
    end

    assert_match(/embeddings or the output layer/, error.message)
  end

  def test_what_torobi_cannot_train_is_refused_with_the_reason
    assert_match(/cuda/, assert_raises(RPEFT::ConfigurationError) { train(device: "cuda") }.message)
    assert_match(/cpu/, assert_raises(RPEFT::ConfigurationError) { train(device: "cpu") }.message)

    bert = JSON.parse(File.read(File.join(@base, "config.json"))).merge("model_type" => "bert")
    File.write(File.join(@base, "config.json"), JSON.generate(bert))

    assert_match(/Qwen2/, assert_raises(RPEFT::ConfigurationError) { train }.message)
  end

  def llama_base(dir = File.join(@tmp, "llama"))
    TinyModel.write_llama_model(dir)
  end

  def llama_base_that_never_ends_a_turn(dir = File.join(@tmp, "llama"))
    base = llama_base(dir)
    File.write(File.join(base, "generation_config.json"),
               JSON.generate("eos_token_id" => TinyModel.vocab.size + 1))
    base
  end

  def test_a_llama_base_trains_on_chat_data
    result = train(base_model: llama_base, dataset_path: chat_data, dataset_format: "messages")

    assert_equal @out, result["adapter_path"]
    refute_empty ::Torobi::AdapterFile.read(@out).tensors
  end

  # (its tokenizer adds a BOS to every text, which opokay's does not: on messages the template
  # writes the BOS itself, but a text dataset would be tokenized without it)
  def test_a_llama_base_is_refused_on_text_data
    error = assert_raises(RPEFT::ConfigurationError) { train(base_model: llama_base) }

    assert_match(/BOS/, error.message)
  end

  def test_chat_data_on_a_llama_base_that_never_ends_a_turn_trains_the_eot_row
    train(base_model: llama_base_that_never_ends_a_turn, dataset_path: chat_data,
          dataset_format: "messages")

    assert_equal [TinyModel.eot_id], ::Torobi::AdapterFile.read(@out).lora.tokens
  end

  def test_the_eot_row_is_in_the_merged_llama_model_and_it_now_stops_there
    base = llama_base_that_never_ends_a_turn
    train(base_model: base, dataset_path: chat_data, dataset_format: "messages",
          learning_rate: 5e-2)
    merged = File.join(@tmp, "merged-llama")
    RPEFT::Torobi::Merger.new.merge(base_dir: base, adapter_dir: @out, output_dir: merged)

    assert_equal [TinyModel.eot_id, TinyModel.vocab.size + 1],
                 JSON.parse(File.read(File.join(merged, "generation_config.json")))["eos_token_id"]
  end

  def test_a_dataset_problem_is_a_dataset_error
    File.write(@data, "{not json")

    assert_raises(RPEFT::DatasetError) { train }
  end

  def test_through_rpeft_s_own_api
    previous = RPEFT.instance_variable_get(:@backend)
    RPEFT.backend = RPEFT::Backend::Torobi.new
    progress = []
    adapter = RPEFT::LoRA.train(model: @base, dataset: @data, rank: 2, alpha: 4, epochs: 2, batch_size: 4,
                                learning_rate: 2e-2, output_dir: File.join(@tmp, "public")) do |p|
      progress << p
    end

    assert_kind_of RPEFT::LoRA::Adapter, adapter
    assert_equal [5], progress.map(&:step), "rpeft logs every 5 steps"
    assert_equal 6, progress.first.total_steps
    assert_kind_of Float, adapter.metadata.dig("training", "train_loss")
    assert_equal 2, adapter.rank
    assert_in_delta(0.05, adapter.dropout)
  ensure
    RPEFT.backend = previous
  end
end
