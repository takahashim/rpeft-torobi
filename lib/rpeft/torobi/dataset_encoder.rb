# frozen_string_literal: true

require "json"

module RPEFT
  module Torobi
    # A JSONL dataset as what training reads: ids, and for each id the id it is to be trained to
    # produce, or -100 for a position that is read as context. A port of rpeft's `_data.py` and
    # the part of `_chat.py` that finds an assistant's turns, step for step: what is trained on
    # is meant to be what the Python backend trains on, since the same file is given to both.
    #
    # **An example is tokenized whole**, and each segment's end is found by tokenizing the text
    # up to it and taking the ids that agree with the whole. Tokenizing segments one by one would
    # give another answer for a tokenizer that marks the start of a piece (SentencePiece writes
    # an answer "hello" as " hello").
    class DatasetEncoder
      IGNORED = -100
      CHUNK = 64

      Example = Data.define(:input_ids, :labels)
      Result = Data.define(:examples, :skipped)

      # The record fields each format reads; `text` is the configurable text column.
      FIELDS = { "text" => ["text"], "completion" => %w[prompt completion],
                 "messages" => ["messages"] }.freeze
      ROLES = %w[system user assistant].freeze

      def initialize(text, format:, max_length:, train_on_prompt: false, text_field: "text",
                     err: $stderr)
        @text = text
        @format = format
        @max_length = max_length
        @train_on_prompt = train_on_prompt
        @fields = format == "text" ? [text_field] : FIELDS.fetch(format)
        @err = err
      end

      # `name` tells the training and evaluation datasets apart in a message.
      def encode(path, name: "dataset")
        records = read(path)
        check_fields(records)

        # (a chat template closes every turn with its own end marker; plain text has none, so an
        # EOS ends the answer, or the model never sees where it ends)
        eos = @format == "messages" ? nil : @text.eos_id
        content_length = eos ? @max_length - 1 : @max_length
        examples = []
        records.each_slice(CHUNK) do |chunk|
          examples.concat(encode_chunk(chunk, eos, content_length))
        end

        kept = examples.compact
        skipped = records.size - kept.size
        reason = "no answer left to train on: a transcript without an assistant reply after its " \
                 "first message, or an answer cut off by max_length #{@max_length}"
        raise DatasetError, "every example in #{name} has #{reason}" if kept.empty?

        if skipped.positive?
          @err&.puts("rpeft: skipped #{skipped} of #{records.size} examples in #{name} with #{reason}")
        end
        Result.new(kept, skipped)
      end

      private

      def read(path)
        records = []
        File.foreach(path, encoding: "utf-8").with_index(1) do |line, number|
          next if line.strip.empty?

          begin
            records << JSON.parse(line)
          rescue JSON::ParserError => e
            raise DatasetError, "line #{number} is not valid JSON: #{e.message}"
          end
        end
        records
      end

      def check_fields(records)
        available = records.flat_map { |r| r.is_a?(Hash) ? r.keys : [] }.uniq
        @fields.each do |field|
          next if available.include?(field)

          raise DatasetError,
                "field '#{field}' not found in dataset (available: #{available.sort.join(", ")})"
        end
      end

      # The records of one chunk as examples (nil for one that is left out). The texts to tokenize
      # for the whole chunk go in one request.
      def encode_chunk(chunk, eos, content_length)
        planned = chunk.map { |record| plan(record) }
        texts = planned.flat_map { |p| [p[:text], *p[:prefixes]] }
        ids = @text.encode(texts).map { |list| list.first(content_length) }
        cursor = 0
        planned.map do |p|
          whole = ids[cursor]
          prefixes = ids[cursor + 1, p[:prefixes].size]
          cursor += 1 + p[:prefixes].size
          assemble(p[:segments], p[:ends], whole, prefixes, eos)
        end
      end

      # A record's segments ([text, trainable] pairs whose concatenation is the whole example), the
      # text, and for each segment the text up to its end, or nil for one that ends the text.
      def plan(record)
        segments = segments_of(record)
        text = segments.map(&:first).join
        offset = 0
        ends = segments.map do |segment, _|
          offset += segment.length
          offset == text.length ? nil : text[0, offset]
        end
        { segments:, text:, ends:, prefixes: ends.compact }
      end

      def segments_of(record)
        case @format
        when "messages"
          messages = messages_of(record)
          if @train_on_prompt
            [[@text.render(without_control_tokens(messages)), true]]
          else
            Chat.segments(@text, messages)
          end
        when "completion" then [[string(record, "prompt"), false],
                                [string(record, "completion"), true]]
        else [[string(record, @fields.first), true]]
        end
      end

      def string(record, field)
        value = record[field]
        unless value.is_a?(String)
          raise DatasetError,
                "a record's '#{field}' is not text: #{value.inspect[0,
                                                                    60]}"
        end

        value
      end

      def messages_of(record)
        messages = record["messages"]
        unless messages.is_a?(Array) && messages.all? do |m|
          m.is_a?(Hash) && ROLES.include?(m["role"])
        end
          raise DatasetError, "message role must be one of #{ROLES.join(", ")}"
        end

        messages
      end

      def without_control_tokens(messages)
        Chat.without_control_tokens(@text, messages)
      end

      def assemble(segments, ends, input_ids, prefix_ids, eos)
        labels = []
        answers = []
        start = 0
        next_prefix = 0
        segments.each_with_index do |(_, trainable), index|
          stop =
            if ends[index].nil?
              input_ids.size
            else
              ids = prefix_ids[next_prefix]
              next_prefix += 1
              [start, common_prefix(ids, input_ids)].max
            end
          ids = input_ids[start...stop]
          labels.concat(trainable || @train_on_prompt ? ids : Array.new(ids.size, IGNORED))
          answers.concat(Array.new(ids.size, trainable))
          start = stop
        end

        input_ids += [eos] if eos
        labels << eos if eos

        # Without prompt training, an answer cut away entirely leaves an example that teaches
        # nothing but to stop.
        cut_away = segments.any? { |text, trainable| trainable && !text.empty? } && answers.none?
        return nil if (!@train_on_prompt && cut_away) || labels.all?(IGNORED)

        Example.new(input_ids.freeze, labels.freeze)
      end

      # The segment's end: how many ids the text up to it shares with the whole.
      def common_prefix(ids, other)
        length = 0
        ids.zip(other).each do |a, b|
          break if b.nil? || a != b

          length += 1
        end
        length
      end
    end
  end
end
