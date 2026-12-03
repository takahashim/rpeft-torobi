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

# On CI a skip is a failure: the tests skip without opokay's binary or torobi's extension, and both
# should come with the gems there, so a skip means they did not, and a run that tested less reads as
# a pass.
if ENV["RPEFT_TOROBI_NO_SKIP"]
  module NoSkip
    def skip(message = nil, _location = nil) = flunk("skipped: #{message}")
  end
  Minitest::Test.prepend(NoSkip)
end
