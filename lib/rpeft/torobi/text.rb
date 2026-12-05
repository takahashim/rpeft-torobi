# frozen_string_literal: true

require "json"

module RPEFT
  module Torobi
    # What turns text into ids and a conversation into text: the model's tokenizer and chat
    # template, which here is opokay's worker, asked before the model is loaded (it reads only
    # the tokenizer then).
    #
    # One tokenizer is used for training and for generation, so the ids that are trained on are
    # the ones generation will be given: rpeft-torobi has no second implementation of either.
    class Text
      CHAT_ML = "<|im_start|>"
      LLAMA_HEADER = "<|start_header_id|>"
      LLAMA_END = "<|eot_id|>"

      # The directory's own files say what the model does with special tokens and templates.
      attr_reader :dir

      def initialize(dir, worker: ::Opokay::Worker)
        @dir = dir
        @worker = worker
        @config = read_json("tokenizer_config.json") || {}
        @process = nil
      end

      def encode(texts)
        return [] if texts.empty?

        process.tokenize(texts)
      end

      # `messages` as the model's chat template writes them: `generation_prompt` ends the text
      # with the start of the assistant's turn, which is what generation reads and training does
      # not.
      def render(messages, generation_prompt: false)
        return fallback(messages, generation_prompt) unless template?

        process.render(messages.map { |m| m.transform_keys(&:to_sym) }, generation_prompt:)["text"]
      end

      # Whether the model has a chat template. One without it is written as plain `role: text`
      # lines, which the tokenizer then adds its special tokens to as it does any text.
      def template?
        !template_text.nil?
      end

      # The template is one opokay writes (ChatML, as Qwen2 does, or Llama 3's): another would
      # be written wrongly rather than not at all.
      def check_template!
        return unless template?
        return if template_text.include?(CHAT_ML)
        return if llama?

        raise ConfigurationError,
              "the chat template of #{dir} is not one opokay writes (ChatML, or Llama 3's): " \
              "train on text or instruction data, or with a model that uses one"
      end

      # What tokenizing a text adds to it that is not in it: a model that starts every text with a
      # BOS would need that in the ids, which opokay's `tokenize` does not give. A template that
      # writes the BOS itself, as Llama's does, leaves nothing to add on messages data, whose
      # ids are the template's for training as they are for generation; any other data would be
      # tokenized without the BOS the model's own tokenizer adds, so it is refused.
      def check_no_bos!(formats: [])
        return unless @config["add_bos_token"] == true
        return if formats.any? && formats.all? { |f| f == "messages" } && template? &&
                  bos && template_text.include?(bos)

        raise ConfigurationError,
              "#{dir} adds a BOS token to every text, which opokay's tokenizer does not: " \
              "only models that do not, and messages data on a model whose template writes " \
              "the BOS itself (Llama), are read"
      end

      def eos_id
        content = token_content(@config["eos_token"])
        return nil unless content

        ids = encode([content]).first
        ids.size == 1 ? ids.first : nil
      end

      # Tokens whose text in a message would end a turn or start another: only the chat template
      # may write them.
      def control_tokens
        @control_tokens ||= begin
          tokens = []
          tokenizer = read_json("tokenizer.json") || {}
          tokenizer.fetch("added_tokens", []).each do |t|
            tokens << t["content"] if t["special"]
          end
          %w[bos_token eos_token unk_token pad_token].each do |k|
            tokens << token_content(@config[k])
          end
          Array(@config["additional_special_tokens"]).each { |t| tokens << token_content(t) }
          tokens.compact.uniq.sort_by { |t| -t.length }
        end
      end

      # The token a turn ends with, as the template writes it (`<|im_end|>` for ChatML,
      # `<|eot_id|>` for Llama 3's).
      def end_of_turn_id
        ids = encode([llama? ? LLAMA_END : "<|im_end|>"]).first
        ids.size == 1 ? ids.first : nil
      end

      # What generation stops at, from the model's generation config.
      def stop_ids
        config = read_json("generation_config.json") || {}
        Array(config["eos_token_id"]).compact
      end

      def close
        @process&.close
        @process = nil
      end

      private

      # Whether the template is Llama 3's, which opokay writes for the llama family.
      def llama?
        template? && template_text.include?(LLAMA_HEADER) && template_text.include?(LLAMA_END)
      end

      # The model's BOS token, as text, when its tokenizer config names one.
      def bos
        token_content(@config["bos_token"])
      end

      def process
        @process ||= @worker.open(dir, log: nil)
      end

      def template_text
        return @template_text if defined?(@template_text)

        @template_text =
          if File.file?(File.join(dir, "chat_template.jinja"))
            File.read(File.join(dir, "chat_template.jinja"))
          elsif (json = read_json("chat_template.json")) && json["chat_template"].is_a?(String)
            json["chat_template"]
          elsif @config["chat_template"].is_a?(String)
            @config["chat_template"]
          end
      end

      def token_content(entry)
        entry.is_a?(Hash) ? entry["content"] : entry
      end

      def read_json(name)
        path = File.join(dir, name)
        File.file?(path) ? JSON.parse(File.read(path)) : nil
      end

      # A tokenizer without a chat template still has to write a conversation the same way each
      # time: `role: text` lines, and for generation the start of the assistant's turn.
      def fallback(messages, generation_prompt)
        text = messages.map do |m|
          "#{m["role"] || m[:role]}: #{m["content"] || m[:content]}"
        end.join("\n")
        generation_prompt ? "#{text}\nassistant:" : text
      end
    end
  end
end
