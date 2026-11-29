# frozen_string_literal: true

require "rpeft"
require "torobi"
require "opokay"

require_relative "torobi/version"
require_relative "torobi/model_source"
require_relative "torobi/hub"
require_relative "torobi/merger"
require_relative "torobi/generator"
require_relative "torobi/text"
require_relative "torobi/chat"
require_relative "torobi/dataset_encoder"
require_relative "torobi/trainer"
require_relative "torobi/fit"
require_relative "torobi/diagnostics"
require_relative "torobi/gguf"
require_relative "torobi/compat"
require_relative "backend/torobi"

module RPEFT
  # RPEFT with no Python: torobi trains and merges, opokay tokenizes and generates.
  #
  #   require "rpeft/torobi"
  #   RPEFT::Torobi.use!
  #   RPEFT::Model.new(path: "Qwen/Qwen2.5-0.5B").generate("The capital of France is")
  #
  # Requiring this changes nothing by itself: rpeft keeps its Python backend until `use!`.
  module Torobi
    # Makes this rpeft's backend, and returns it.
    def self.use!
      require "rpeft/cli"
      Compat.apply!
      RPEFT.backend = RPEFT::Backend::Torobi.new
    end
  end
end
