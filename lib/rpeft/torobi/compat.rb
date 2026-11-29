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

      # `rpeft doctor` prints a Python line, and says a llama.cpp checkout is needed for GGUF.
      module Doctor
        private

        def render_python(python)
          python ? super : line("Python", "not used")
        end

        # The converter is opokay's, not a llama.cpp checkout's.
        def render_gguf(gguf)
          return super unless RPEFT.backend.is_a?(RPEFT::Backend::Torobi)

          bin = ::Opokay::Worker.bin
          line "GGUF", File.executable?(bin) ? "OK opokay convert (#{bin})" : "NG no opokay at #{bin}"
          quantizer = (gguf || {})["quantizer"]
          line "Quantizer",
               quantizer ? "OK #{quantizer}" : "no llama-quantize (optional, for q6_k, q5_k_m, and q4_k_m)"
        end
      end

      def self.apply!
        gguf = RPEFT::GGUF.singleton_class
        gguf.prepend(RPEFT::Torobi::GGUF) unless gguf.ancestors.include?(RPEFT::Torobi::GGUF)
        RPEFT::Diagnosis.prepend(Diagnosis) unless RPEFT::Diagnosis.ancestors.include?(Diagnosis)
        return unless defined?(RPEFT::CLI::Doctor) && !RPEFT::CLI::Doctor.ancestors.include?(Doctor)

        RPEFT::CLI::Doctor.prepend(Doctor)
      end
    end
  end
end
