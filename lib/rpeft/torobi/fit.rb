# frozen_string_literal: true

require "fileutils"
require "json"

module RPEFT
  module Torobi
    # The loop of a fine-tune, as the Hugging Face `Trainer` runs it: epochs of shuffled batches,
    # a rate that falls in a line to zero, a log line every `logging_steps` steps, an evaluation
    # at the end of each epoch and, if asked, a checkpoint there.
    class Fit
      attr_reader :global_step, :history, :eval_loss

      def initialize(config, session, batcher, train, eval, output_dir, on_progress)
        @config = config
        @session = session
        @batcher = batcher
        @train = train
        @eval = eval
        @output_dir = output_dir
        @on_progress = on_progress
        @global_step = 0
        @epochs_done = 0
        @loss_sum = 0.0
        @window = []
        @history = []
        @eval_loss = nil
      end

      # The mean of every step's loss, which is what the Trainer reports as `train_loss`.
      def train_loss = @global_step.zero? ? 0.0 : @loss_sum / @global_step

      def run
        epochs = @config.fetch("epochs")
        batch = @config.fetch("batch_size")
        @steps_per_epoch = (@train.size.to_f / batch).ceil
        @total = @steps_per_epoch * epochs
        @curve = ::Torobi::Policies::Linear.new(peak: @config.fetch("learning_rate"), total: @total,
                                                warmup: 0)
        (@epochs_done...epochs).each do |epoch|
          shuffled(epoch).each_slice(batch) { |indices| step(indices.map { |i| @train[i] }) }
          @epochs_done = epoch + 1
          evaluate
          checkpoint
        end
      end

      # The order of `size` examples in an epoch: the run's seed and the epoch, so that a run that
      # is resumed shuffles the epochs it has still to do as a continuous one would (and so that
      # script/parity can give the Python backend the same order).
      def self.order(size, seed:, epoch:) = (0...size).to_a.shuffle(random: Random.new(seed + epoch))

      # The checkpoint a run in `output_dir` stopped after, if there is one: the latest.
      def self.latest_checkpoint(output_dir)
        Dir.glob(File.join(output_dir, Trainer::TRAINER_DIR, "checkpoint-*"))
           .max_by { |dir| dir[/checkpoint-(\d+)\z/, 1].to_i }
      end

      # The optimizer as a checkpoint recorded it. A session restores a checkpoint only if it was
      # opened with the optimizer the checkpoint was written by, and that includes the rate the
      # schedule had last set.
      def self.recorded_optimizer(checkpoint)
        JSON.parse(File.read(File.join(checkpoint, "manifest.json"))).fetch("optimizer")
            .transform_keys(&:to_sym).transform_values { |v| v.is_a?(String) ? v.to_sym : v }
      end

      # Picks up where the last checkpoint left off. A run with none starts from the beginning.
      def resume
        found = self.class.latest_checkpoint(@output_dir)
        return unless found

        position = @session.restore(found)
        unless position.is_a?(Hash) && position["epochs_done"]
          raise TrainingError, "#{found} does not say where in the run it was taken"
        end

        @epochs_done = position["epochs_done"]
        @global_step = position["step"]
        @loss_sum = position["loss_sum"]
        @history = position["history"]
        @eval_loss = position["eval_loss"]
      end

      private

      def shuffled(epoch) = self.class.order(@train.size, seed: @config.fetch("seed", 42), epoch:)

      def step(examples)
        denominator = [@batcher.positions(examples), 1].max
        @session.adjust(lr: @curve.at(@global_step))
        loss = 0.0
        parts(examples).each do |part|
          loss += @session.accumulate(@batcher.fields(part, denominator))
        end
        @session.apply!
        @global_step += 1
        @loss_sum += loss
        @window << loss
        log if (@global_step % @config.fetch("logging_steps", 5)).zero?
      end

      # A batch that holds more tokens than a part may is trained in parts. Each part's loss is
      # over the whole batch's positions, so the parts' gradients, which add, are the batch's.
      def parts(examples)
        per_part = [part_tokens / @batcher.seq, 1].max
        examples.each_slice(per_part).to_a
      end

      # How many tokens a part holds: `part_tokens` in the config (which rpeft does not send),
      # or RPEFT_TOROBI_PART_TOKENS for a machine with less memory than the default is for.
      def part_tokens
        @config["part_tokens"] || ENV["RPEFT_TOROBI_PART_TOKENS"]&.to_i || Trainer::PART_TOKENS
      end

      # The rate is the one the step just taken was made at, as the Trainer reads it before its
      # scheduler moves on (Transformers 4.56 and later): the last line's is not zero.
      def log
        entry = { "step" => @global_step, "epoch" => @global_step.to_f / @steps_per_epoch,
                  "loss" => (@window.sum / @window.size).round(4),
                  "learning_rate" => @curve.at(@global_step - 1) }
        @window = []
        report(entry)
      end

      def evaluate
        return unless @eval

        total = 0.0
        @eval.each_slice(Trainer::EVAL_BATCH) do |examples|
          loss = @session.evaluate(@batcher.fields(examples, [@batcher.positions(examples), 1].max))
          total += loss * examples.size
        end
        @eval_loss = total / @eval.size
        report({ "step" => @global_step, "epoch" => @epochs_done.to_f, "eval_loss" => @eval_loss })
      end

      def report(entry)
        @history << entry
        @on_progress&.call(entry.merge("total_steps" => @total))
      end

      # One checkpoint at a time, and only what trains in it (the adapter and its optimizer state, a
      # few megabytes: the base is the one a resume opens the session with). Only the last is what a
      # resume reads.
      def checkpoint
        return unless @config["save_strategy"] == "epoch"

        root = File.join(@output_dir, Trainer::TRAINER_DIR)
        dir = File.join(root, "checkpoint-#{@global_step}")
        at = { "epochs_done" => @epochs_done, "step" => @global_step, "loss_sum" => @loss_sum,
               "history" => @history, "eval_loss" => @eval_loss }
        @session.checkpoint!(dir, at:, light: true)
        Dir.glob(File.join(root, "checkpoint-*")).each do |other|
          FileUtils.rm_rf(other) unless other == dir
        end
      end
    end
  end
end
