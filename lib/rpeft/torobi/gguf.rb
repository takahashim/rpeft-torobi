# frozen_string_literal: true

module RPEFT
  module Torobi
    # `Model#export_gguf` without Python.
    #
    # rpeft's GGUF export does not go through a backend: it runs llama.cpp's `convert_hf_to_gguf.py`
    # with Python, and `gguf_new_metadata.py` to take the chat template out. `opokay convert` writes
    # the same file (its tensors are byte for byte the converter's, for f32, f16, bf16 and Q8_0) and
    # takes the chat template out as it writes, so those two are what this replaces. Everything
    # around them is rpeft's own and is kept: the checks on the model directory, the output that
    # must not exist, a file written beside its destination and linked into place, `llama-quantize`
    # for the K-quant types (a C++ program: no Python in it).
    #
    # **A stand-in for a change to rpeft** (docs/rpeft-torobi.md section 8): it is applied only by
    # `RPEFT::Torobi.use!`, and does nothing unless this is the backend in use.
    module GGUF
      CHAT_TEMPLATE = :rpeft_torobi_chat_template

      def export(model_dir, output, quantize: :q8_0, chat_template: true, llama_cpp: nil, llama_quantize: nil)
        return super unless torobi?

        Thread.current[CHAT_TEMPLATE] = chat_template
        super
      ensure
        Thread.current[CHAT_TEMPLATE] = nil
      end

      private

      def torobi? = RPEFT.backend.is_a?(RPEFT::Backend::Torobi)

      # No llama.cpp checkout is needed: the converter is opokay.
      def llama_cpp_directory(llama_cpp)
        return super unless torobi?

        llama_cpp ? super : nil
      end

      def converter_path(llama_cpp_dir)
        return super unless torobi?

        bin = ::Opokay::Worker.bin
        unless File.executable?(bin)
          raise DependencyError,
                "opokay is not installed (looked for #{bin}): `cargo build --release -p opokay`, " \
                "or put it on PATH, or set OPOKAY_BIN"
        end
        bin
      end

      # The chat template is left out by `opokay convert` itself.
      def metadata_editor_path(llama_cpp_dir)
        torobi? ? nil : super
      end

      def convert(model_dir, output, outtype, converter, env)
        return super unless torobi?

        argv = [converter, "convert", model_dir, "-o", output, "--outtype", outtype]
        argv << "--no-chat-template" if Thread.current[CHAT_TEMPLATE] == false
        run(argv, "opokay convert", env)
      end
    end
  end
end
