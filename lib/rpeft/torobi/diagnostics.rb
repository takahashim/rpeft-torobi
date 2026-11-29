# frozen_string_literal: true

module RPEFT
  module Torobi
    # What `RPEFT.check` and `rpeft doctor` report: not Python's libraries, but what this runs on.
    module Diagnostics
      REQUIRED = %w[torobi opokay].freeze

      module_function

      def report(bin: ::Opokay::Worker.bin)
        metal = RUBY_PLATFORM.match?(/arm64-darwin|aarch64-darwin/)
        {
          "python" => nil,
          "backend_version" => RPEFT::Torobi::VERSION,
          "required_libraries" => REQUIRED,
          "libraries" => {
            "torobi" => torobi_entry,
            "opokay" => { "installed" => File.executable?(bin), "version" => bin }
          },
          "device" => {
            "cuda" => { "available" => false, "device_name" => nil },
            "mps" => { "available" => metal, "built" => metal },
            "recommended" => metal ? "mps" : "cpu"
          }
        }
      end

      def torobi_entry
        ready = defined?(::Torobi::Session) ? true : false
        { "installed" => ready, "version" => ::Torobi::VERSION }
      end
    end
  end
end
