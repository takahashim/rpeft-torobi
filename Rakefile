# frozen_string_literal: true

require "minitest/test_task"
require "rubocop/rake_task"

Minitest::TestTask.create(:test) do |t|
  t.test_globs = ["test/**/*_test.rb"]
  t.warning = true
end

RuboCop::RakeTask.new

task default: %i[rubocop test]

# Not in the default: it needs Python with rpeft's packages and a real model, and takes a minute.
desc "train the same LoRA on rpeft's Python backend and here, and say where they differ (script/parity.rb)"
task :parity do
  ruby "script/parity.rb", *ENV.fetch("PARITY_ARGS", "").split
end
