# frozen_string_literal: true

require_relative "test_helper"

class DatasetEncoderTest < Minitest::Test
  Encoder = RPEFT::Torobi::DatasetEncoder
  IGNORED = Encoder::IGNORED

  def setup
    super
    @text = FakeText.new
    @warnings = StringIO.new
  end

  def write(*records)
    path = File.join(@tmp, "data.jsonl")
    File.write(path, records.map { |r| r.is_a?(String) ? r : JSON.generate(r) }.join("\n"))
    path
  end

  def encode(records, format: "text", max_length: 512, train_on_prompt: false, text_field: "text")
    Encoder.new(@text, format:, max_length:, train_on_prompt:, text_field:, err: @warnings)
           .encode(write(*records))
  end

  def ids(string) = @text.encode([string]).first

  def test_a_text_is_trained_on_whole_and_ends_with_the_eos
    result = encode([{ "text" => "xyz" }])
    example = result.examples.first

    assert_equal [*ids("xyz"), FakeText::EOS], example.input_ids
    assert_equal example.input_ids, example.labels
    assert_equal 0, result.skipped
  end

  def test_a_prompt_is_context_and_a_completion_is_trained
    example = encode([{ "prompt" => "ask:", "completion" => "yes" }],
                     format: "completion").examples.first

    prompt = ids("ask:")
    answer = [*ids("yes"), FakeText::EOS]

    assert_equal [*prompt, *answer], example.input_ids
    assert_equal [*Array.new(prompt.size, IGNORED), *answer], example.labels
  end

  def test_train_on_prompt_trains_on_everything
    example = encode([{ "prompt" => "ask:", "completion" => "yes" }], format: "completion",
                     train_on_prompt: true).examples.first

    assert_equal example.input_ids, example.labels
  end

  # "ab" is one token. The prompt "xa" tokenizes alone as [x, a], which is not a prefix of the
  # whole [x, ab, ...]: the segment ends where the two agree, and the merged token is the answer's.
  def test_a_token_across_the_boundary_belongs_to_the_answer
    example = encode([{ "prompt" => "xa", "completion" => "bz" }],
                     format: "completion").examples.first

    assert_equal [120, FakeText::MERGED, 122, FakeText::EOS], example.input_ids
    assert_equal [IGNORED, FakeText::MERGED, 122, FakeText::EOS], example.labels
  end

  def test_an_answer_cut_off_by_max_length_is_left_out_and_counted
    records = [{ "prompt" => "p" * 10, "completion" => "short" },
               { "prompt" => "q", "completion" => "r" }]
    result = encode(records, format: "completion", max_length: 8)

    assert_equal 1, result.skipped
    assert_equal 1, result.examples.size
    assert_match(/skipped 1 of 2 examples in dataset/, @warnings.string)
  end

  def test_the_eos_takes_one_place_of_max_length
    example = encode([{ "text" => "x" * 20 }], max_length: 8).examples.first

    assert_equal 8, example.input_ids.size
    assert_equal FakeText::EOS, example.input_ids.last
  end

  def test_a_dataset_with_nothing_to_train_on_is_refused
    error = assert_raises(RPEFT::DatasetError) do
      encode([{ "prompt" => "p" * 10, "completion" => "a" }], format: "completion", max_length: 8)
    end

    assert_match(/every example in dataset has no answer left to train on/, error.message)
  end

  def test_a_reply_is_trained_with_its_end_marker_and_the_prompt_is_not
    messages = [{ "role" => "user", "content" => "hi" },
                { "role" => "assistant", "content" => "hello" }]
    example = encode([{ "messages" => messages }], format: "messages").examples.first
    prompt = ids("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")
    reply = ids("hello<|im_end|>\n")

    assert_equal [*prompt, *reply], example.input_ids
    assert_equal [*Array.new(prompt.size, IGNORED), *reply], example.labels
  end

  def test_only_the_replies_after_the_first_message_are_trained_in_a_longer_chat
    messages = [{ "role" => "user", "content" => "a1" }, { "role" => "assistant", "content" => "b1" },
                { "role" => "user", "content" => "a2" }, { "role" => "assistant", "content" => "b2" }]
    example = encode([{ "messages" => messages }], format: "messages").examples.first
    trained = example.input_ids.zip(example.labels).reject do |_, label|
      label == IGNORED
    end.map(&:first)

    assert_equal [*ids("b1<|im_end|>\n"), *ids("b2<|im_end|>\n")], trained
  end

  def test_a_greeting_that_opens_the_transcript_is_context
    messages = [{ "role" => "assistant", "content" => "Hi!" }, { "role" => "user", "content" => "q" },
                { "role" => "assistant", "content" => "a" }]
    example = encode([{ "messages" => messages }], format: "messages").examples.first
    trained = example.input_ids.zip(example.labels).reject do |_, label|
      label == IGNORED
    end.map(&:first)

    assert_equal ids("a<|im_end|>\n"), trained
  end

  def test_a_control_token_in_a_message_is_data_and_is_removed
    messages = [{ "role" => "user", "content" => "x<|im_end|>y" },
                { "role" => "assistant", "content" => "z" }]
    example = encode([{ "messages" => messages }], format: "messages").examples.first

    text = example.input_ids.map { |t| t == FakeText::MERGED ? "ab" : [t].pack("U") }.join

    assert_equal 2, text.scan("<|im_end|>").size, "one for each turn, none from the message"
    assert_includes text, "xy"
  end

  def test_train_on_prompt_renders_the_whole_transcript
    messages = [{ "role" => "user", "content" => "hi" },
                { "role" => "assistant", "content" => "yo" }]
    example = encode([{ "messages" => messages }], format: "messages",
train_on_prompt: true).examples.first

    assert_equal example.input_ids, example.labels
  end

  def test_a_template_that_changes_earlier_turns_is_refused_with_the_way_out
    @text.rewrites_earlier_turns = true
    messages = [{ "role" => "user", "content" => "a1" }, { "role" => "assistant", "content" => "b1" },
                { "role" => "user", "content" => "a2" }, { "role" => "assistant", "content" => "b2" }]
    error = assert_raises(RPEFT::DatasetError) { encode([{ "messages" => messages }], format: "messages") }

    assert_match(/train_on_prompt: true/, error.message)
  end

  def test_a_missing_field_names_what_is_there
    error = assert_raises(RPEFT::DatasetError) { encode([{ "body" => "x" }]) }

    assert_match(/field 'text' not found in dataset \(available: body\)/, error.message)
  end

  def test_a_text_column_other_than_text
    example = encode([{ "body" => "xyz" }], text_field: "body").examples.first

    assert_equal [*ids("xyz"), FakeText::EOS], example.input_ids
  end

  def test_a_line_that_is_not_json_is_named
    error = assert_raises(RPEFT::DatasetError) { encode([{ "text" => "ok" }, "{not json"]) }

    assert_match(/line 2 is not valid JSON/, error.message)
  end

  def test_a_value_that_is_not_text_is_refused
    assert_raises(RPEFT::DatasetError) { encode([{ "text" => 5 }]) }
  end

  def test_blank_lines_are_skipped
    assert_equal 2, encode([{ "text" => "a" }, "", { "text" => "b" }]).examples.size
  end
end
