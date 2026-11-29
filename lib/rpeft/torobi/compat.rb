# frozen_string_literal: true

module RPEFT
  module Torobi
    # Three places where rpeft assumes the Python backend, made to follow the one in use. Each is
    # a small change to rpeft itself, and is meant to go there (docs/rpeft-torobi.md in torobi);
    # until then this applies them, only when `RPEFT::Torobi.use!` is called.
    module Compat
      # `RPEFT.check` calls a backend "degraded" unless torch, transformers, peft, datasets and
      # accelerate are installed. A backend may name what it needs instead.
      module Diagnosis
        private

        def status_of(diagnostics)
          required = diagnostics["required_libraries"]
          return super unless required

          libraries = diagnostics["libraries"] || {}
          unusable = required.reject do |name|
            libraries.dig(name, "installed") && !libraries.dig(name, "outdated")
          end
          unusable.empty? ? "ok" : "degraded"
        end
      end

      # `rpeft doctor` prints a Python line.
      module Doctor
        private

        def render_python(python)
          python ? super : line("Python", "not used")
        end
      end

      def self.apply!
        RPEFT::Diagnosis.prepend(Diagnosis) unless RPEFT::Diagnosis.ancestors.include?(Diagnosis)
        return unless defined?(RPEFT::CLI::Doctor) && !RPEFT::CLI::Doctor.ancestors.include?(Doctor)

        RPEFT::CLI::Doctor.prepend(Doctor)
      end
    end
  end
end
