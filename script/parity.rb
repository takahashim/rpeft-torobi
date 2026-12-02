#!/usr/bin/env ruby
# frozen_string_literal: true

# Trains the same LoRA on rpeft's Python backend and on rpeft-torobi, with the run's chance taken
# out, and says where the two differ. Each part of a run that is random elsewhere is made the same:
#
# - the adapter starts where PEFT drew it (script/parity.py saves it before any step, and this run
#   imports it: `initial_adapter`);
# - the examples come in rpeft-torobi's order in both (`RPEFT::Torobi::Fit.order`, given to the
#   Trainer as its sampler);
# - there is no dropout.
#
# What is left is arithmetic, so the two should agree step for step: the dataset token for token,
# the learning rate exactly, the loss and the trained adapter to the rounding of two float32 runs.
# A difference beyond that is a difference in what the two backends do.
#
# Since the run starts from PEFT's adapter, torobi's own start is checked apart: an adapter torobi
# draws has its A as wide as PEFT's, matrix by matrix. (It is taken after one step at a learning
# rate of 1e-12, which moves A by about that: a schedule needs a rate above 0.)
#
#   PYTHON=.venv/bin/python bundle exec ruby script/parity.rb --dataset ../rpeft/examples/ruby_answers.jsonl
#
# PYTHON is an interpreter with rpeft's packages (torch, transformers, peft, datasets, accelerate);
# by default .venv/bin/python here. Needs the model in the Hugging Face cache or on the Hub.

require "bundler/setup"
require "fileutils"
require "json"
require "optparse"
require "tmpdir"
require "rpeft"
require "rpeft/torobi"

class Parity
  DEFAULTS = {
    model: "Qwen/Qwen2.5-0.5B", dataset: ENV.fetch("PARITY_DATASET", nil), format: "text", epochs: 1,
    batch_size: 4, learning_rate: 2e-4, max_length: 512, rank: 8, alpha: 16, seed: 42,
    loss_tolerance: 2e-3, adapter_tolerance: 1e-2, width_tolerance: 0.1, keep: nil
  }.freeze

  def self.options(argv)
    options = DEFAULTS.dup
    OptionParser.new do |o|
      o.banner = "usage: parity.rb --dataset FILE [options]"
      o.on("--model MODEL", "base model (default: #{options[:model]})") { |v| options[:model] = v }
      o.on("--dataset FILE", "JSONL training data (or PARITY_DATASET)") { |v| options[:dataset] = v }
      o.on("--format FORMAT", "text, instruction or messages (default: text)") { |v| options[:format] = v }
      o.on("--epochs N", Integer, "(default: 1)") { |v| options[:epochs] = v }
      o.on("--batch-size N", Integer, "(default: 4)") { |v| options[:batch_size] = v }
      o.on("--learning-rate F", Float, "(default: 2e-4)") { |v| options[:learning_rate] = v }
      o.on("--max-length N", Integer, "(default: 512)") { |v| options[:max_length] = v }
      o.on("--loss-tolerance F", Float, "largest loss difference at a step (default: 2e-3)") do |v|
        options[:loss_tolerance] = v
      end
      o.on("--adapter-tolerance F", Float,
           "largest difference of a matrix, over how far training moved it (default: 1e-2)") do |v|
        options[:adapter_tolerance] = v
      end
      o.on("--keep DIR", "write the runs to DIR and keep them") { |v| options[:keep] = v }
    end.parse!(argv)
    abort "parity.rb: --dataset (or PARITY_DATASET) is needed" unless options[:dataset]
    options.merge(dataset: File.expand_path(options[:dataset]))
  end

  def initialize(options, python:)
    @o = options
    @python = python
    @failures = []
  end

  # Whether the two runs are the same; what differs is said on the way.
  def run
    @work = @o[:keep] ? File.expand_path(@o[:keep]) : Dir.mktmpdir("rpeft-torobi-parity-")
    FileUtils.mkdir_p(@work)
    examples = encode
    theirs = run_python(Array.new(@o[:epochs]) do |epoch|
      RPEFT::Torobi::Fit.order(examples.size, seed: @o[:seed], epoch:)
    end)
    compare_datasets(examples, theirs)
    compare_steps(theirs["history"], train(dataset: @o[:dataset], output: path("torobi"),
                                           learning_rate: @o[:learning_rate], epochs: @o[:epochs],
                                           initial_adapter: path("initial")))
    compare_start
    compare_adapters
    report
  ensure
    FileUtils.rm_rf(@work) if @work && !@o[:keep]
  end

  private

  def path(name) = File.join(@work, name)
  def say(line) = puts(line)
  def fail!(line) = @failures << line

  # The dataset as rpeft-torobi encodes it.
  def encode
    text = RPEFT::Torobi::Text.new(RPEFT::Torobi::ModelSource.resolve(@o[:model]))
    RPEFT::Torobi::DatasetEncoder.new(text, format: @o[:format], max_length: @o[:max_length],
                                            train_on_prompt: false, text_field: "text")
                                 .encode(@o[:dataset]).examples
  ensure
    text&.close
  end

  # The Python backend's run (script/parity.py): its log, the order it took and its dataset.
  def run_python(order)
    job = { rpeft_python: File.join(Gem.loaded_specs.fetch("rpeft").full_gem_path, "python"),
            out_dir: @work, model_dir: RPEFT::Torobi::ModelSource.resolve(@o[:model]), order:,
            **@o.slice(:dataset, :format, :max_length, :rank, :alpha, :seed, :epochs, :batch_size,
                       :learning_rate) }
    File.write(path("job.json"), JSON.generate(job))
    say "Python backend: #{@python}"
    log = path("python.log")
    ok = system(@python, "-I", File.join(__dir__, "parity.py"), path("job.json"), out: log, err: log)
    abort "parity.rb: the Python run failed (#{@o[:keep] ? log : "--keep DIR keeps its log"})" unless ok

    run = JSON.parse(File.read(path("python_run.json")))
    fail! "the Trainer took another order than it was given" unless run["order"] == order
    run.merge("examples" => JSON.parse(File.read(path("python_examples.json")))["examples"])
  end

  # A run of rpeft-torobi through rpeft's backend contract, with a log line every step.
  def train(dataset:, output:, learning_rate:, epochs:, initial_adapter: nil)
    steps = []
    config = { "base_model" => @o[:model], "dataset_path" => dataset, "dataset_format" => @o[:format],
               "output_dir" => output,
               "lora" => { "r" => @o[:rank], "alpha" => @o[:alpha], "dropout" => 0.0 },
               "epochs" => epochs, "batch_size" => @o[:batch_size], "learning_rate" => learning_rate,
               "max_length" => @o[:max_length], "train_on_prompt" => false, "seed" => @o[:seed],
               "logging_steps" => 1, "initial_adapter" => initial_adapter }.compact
    RPEFT::Backend::Torobi.new.train_lora(config) { |entry| steps << entry if entry["loss"] }
    steps
  end

  def compare_datasets(ours, theirs)
    difference = dataset_difference(ours, theirs["examples"])
    say "dataset: #{difference || "#{ours.size} examples, the same tokens and labels"}"
    fail! "dataset: #{difference}" if difference
  end

  # The first difference between the two encodings of the dataset, nil if there is none.
  def dataset_difference(ours, theirs)
    if ours.size != theirs.size
      return "#{ours.size} examples here, #{theirs.size} in Python (one of them skipped some)"
    end

    ours.zip(theirs).each_with_index do |(a, b), i|
      field = %w[input_ids labels].find { |f| a.public_send(f) != b[f] }
      next unless field

      mine = a.public_send(field)
      at = mine.zip(b[field]).index { |x, y| x != y } || [mine.size, b[field].size].min
      return "example #{i}: #{field} differ from position #{at} (here #{mine[at, 5]}, " \
             "Python #{b[field][at, 5]}; lengths #{mine.size} and #{b[field].size})"
    end
    nil
  end

  def compare_steps(theirs, ours)
    say "step  Python     torobi     |diff|    learning rate"
    fail! "#{ours.size} steps here, #{theirs.size} in Python" if ours.size != theirs.size
    worst = theirs.zip(ours).take_while { |_, tb| tb }.map { |py, tb| compare_step(py, tb) }.max || 0.0
    return unless worst > @o[:loss_tolerance]

    fail! format("loss: the steps differ by up to %.4f (tolerance %.4f)", worst, @o[:loss_tolerance])
  end

  # The loss difference at a step (and a failure if its learning rate is another).
  def compare_step(python, torobi)
    step = python["step"]
    fail! "step #{step} in Python is step #{torobi["step"]} here" if step != torobi["step"]
    same_rate = (python["learning_rate"] - torobi["learning_rate"]).abs <= 1e-12 * @o[:learning_rate]
    fail! "step #{step}: rate #{torobi["learning_rate"]}, not #{python["learning_rate"]}" unless same_rate
    diff = (python["loss"] - torobi["loss"]).abs
    say format("%-5d %-10.4f %-10.4f %-9.4f %s", python["step"], python["loss"], torobi["loss"], diff,
               same_rate ? "same" : "#{python["learning_rate"]} / #{torobi["learning_rate"]}")
    diff
  end

  # How wide torobi draws each A, over how wide PEFT drew it (the norms of the two: the same bound
  # gives about 1, torobi 0.1.0's gave 2.45).
  def compare_start
    sample = path("first_batch.jsonl")
    File.write(sample, File.foreach(@o[:dataset]).first(@o[:batch_size]).join)
    train(dataset: sample, output: path("torobi_start"), learning_rate: 1e-12, epochs: 1)
    drawn, peft = [path("torobi_start"), path("initial")].map { |d| Torobi::AdapterFile.read(d).tensors }
    widths = peft.keys.grep(/lora_A/).map { |name| norm(drawn.fetch(name)) / norm(peft.fetch(name)) }
    say format("start: torobi draws A %.3f to %.3f times as wide as PEFT", widths.min, widths.max)
    return if widths.all? { |w| (w - 1).abs <= @o[:width_tolerance] }

    fail! format("start: torobi draws A %.2f to %.2f times as wide as PEFT does", widths.min, widths.max)
  end

  # How far apart the two runs moved each matrix: the norm of the difference of the trained matrices,
  # over the norm of what the Python run changed it by (from the start both had). An entry by entry
  # measure would not do: an entry of B whose gradient is near zero goes up in one run and down in the
  # other, as Adam's step is about the same size whatever the gradient's.
  def compare_adapters
    ours, theirs, start = %w[torobi python initial].map { |d| Torobi::AdapterFile.read(path(d)).tensors }
    fail! "the two adapters hold other matrices" unless ours.keys.sort == theirs.keys.sort
    apart = theirs.to_h do |name, t|
      moved = norm(t.to_a.flatten.zip(start.fetch(name).to_a.flatten).map { |x, y| x - y })
      gap = norm(ours.fetch(name).to_a.flatten.zip(t.to_a.flatten).map { |x, y| x - y })
      [name, gap / [moved, 1e-30].max]
    end
    name, most = apart.max_by { |_, d| d }
    say format("adapter: %d matrices; the furthest apart is %s, by %.2e of how far training moved it",
               apart.size, name, most)
    return unless most > @o[:adapter_tolerance]

    fail! format("adapter: %s is apart by %.2e of how far training moved it (tolerance %.0e)", name, most,
                 @o[:adapter_tolerance])
  end

  def norm(values) = Math.sqrt((values.respond_to?(:to_a) ? values.to_a.flatten : values).sum { |x| x * x })

  def report # rubocop:disable Naming/PredicateMethod -- what it says is the point; the result is the exit
    if @failures.empty?
      say "parity: the same run"
      return true
    end

    say "parity: #{@failures.size} difference#{"s" if @failures.size > 1}"
    @failures.each { |f| say "  - #{f}" }
    false
  end
end

python = ENV["PYTHON"] || File.expand_path("../.venv/bin/python", __dir__)
unless File.executable?(python)
  abort "parity.rb: no Python at #{python} (set PYTHON to one with rpeft's packages)"
end
exit(Parity.new(Parity.options(ARGV), python:).run ? 0 : 1)
