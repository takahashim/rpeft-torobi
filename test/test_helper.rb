# frozen_string_literal: true

$LOAD_PATH.unshift File.expand_path("../lib", __dir__)

require "fileutils"
require "json"
require "minitest/autorun"
require "tmpdir"
require "rpeft/torobi"
require_relative "support/tiny_model"
require_relative "support/fakes"

# Everything that writes goes under one directory that is removed afterwards: a test that
# leaves a model behind fills a disk (they are small here, and the real ones are not).
module TempDirs
  def setup
    super
    @tmp = Dir.mktmpdir("rpeft-torobi-test")
  end

  def teardown
    FileUtils.remove_entry(@tmp) if @tmp && File.exist?(@tmp)
    super
  end
end

Minitest::Test.include(TempDirs)
