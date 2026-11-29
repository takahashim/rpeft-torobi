# frozen_string_literal: true

module RPEFT
  module Torobi
    # A conversation as text, and which parts of it a model is to learn to write: a port of the
    # chat part of rpeft's `_chat.py`.
    module Chat
      module_function

      # `[text, trainable]` pairs whose concatenation is the rendered transcript, trainable for the
      # assistant's turns. Each assistant turn is found by rendering the transcript up to the start
      # of the turn and up to its end: the difference is what the model writes at inference, the
      # turn's end marker included.
      def segments(text, messages)
        messages = without_control_tokens(text, messages)
        rendered = text.render(messages)
        pairs = []
        position = 0
        messages.each_with_index do |message, index|
          # A turn that opens the transcript answers nothing, such as a greeting, so it is read as
          # context. Locating it would also mean rendering an empty transcript, which templates refuse.
          next if index.zero? || message["role"] != "assistant"

          start = text.render(messages.first(index), generation_prompt: true)
          through = text.render(messages.first(index + 1))
          # Some templates write earlier turns differently once the conversation goes on, such as
          # dropping reasoning from past replies. The turn then cannot be found, and guessing would
          # train on the wrong text.
          unless rendered.start_with?(through) && through.start_with?(start) && start.length >= position
            raise DatasetError,
                  "the chat template renders earlier turns differently as the conversation goes on, " \
                  "so the assistant's replies cannot be located; pass train_on_prompt: true " \
                  "(--train-on-prompt in the CLI) to train on the whole transcript"
          end

          pairs << [rendered[position...start.length], false]
          pairs << [rendered[start.length...through.length], true]
          position = through.length
        end
        pairs << [rendered[position..], false]
        pairs.reject { |segment, _| segment.empty? }
      end

      # The rendered text is tokenized as a whole, so a control token such as `<|im_end|>` written
      # inside a message would end the turn there and the rest would be read as a turn of its own.
      # Message text is data, so such tokens are removed from it; only the template writes them.
      def without_control_tokens(text, messages)
        tokens = text.control_tokens
        return messages if tokens.empty?

        messages.map do |message|
          content = message["content"]
          content.is_a?(String) ? message.merge("content" => strip(content, tokens)) : message
        end
      end

      # Repeated until stable, so removing one token cannot join its neighbours into another.
      def strip(content, tokens)
        loop do
          stripped = tokens.reduce(content) { |s, token| s.gsub(token, "") }
          return stripped if stripped == content

          content = stripped
        end
      end
    end
  end
end
