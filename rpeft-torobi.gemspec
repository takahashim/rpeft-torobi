# frozen_string_literal: true

require_relative "lib/rpeft/torobi/version"

Gem::Specification.new do |spec|
  spec.name    = "rpeft-torobi"
  spec.version = RPEFT::Torobi::VERSION
  spec.authors = ["takahashim"]
  spec.email   = ["takahashimm@gmail.com"]

  spec.summary     = "RPEFT without Python: LoRA fine-tuning on torobi and generation on opokay."
  spec.description = "A backend for rpeft (LoRA fine-tuning of language models from Ruby) that " \
                     "does the work with torobi (training and merging, on MLX) and opokay " \
                     "(tokenizing, chat templates, generation and GGUF), so RPEFT::LoRA.train, " \
                     "Adapter#merge and Model#generate need no Python."
  spec.homepage = "https://github.com/takahashim/rpeft-torobi"
  spec.license  = "MIT"
  spec.metadata = { "rubygems_mfa_required" => "true" }
  spec.required_ruby_version = ">= 3.3"

  spec.files       = Dir["lib/**/*.rb", "exe/*", "README.md", "CHANGELOG.md", "LICENSE"]
  spec.bindir      = "exe"
  spec.executables = ["rpeft-torobi"]
  spec.require_paths = ["lib"]

  spec.add_dependency "opokay", "~> 0.1", ">= 0.1.3" # carries the opokay binary on arm64-darwin; 0.1.3's reads Llama
  spec.add_dependency "rpeft", ">= 0.5"
  spec.add_dependency "torobi", "~> 0.1", ">= 0.1.2"

  spec.add_development_dependency "minitest", "~> 5.0"
  spec.add_development_dependency "rake", "~> 13.0"
  spec.add_development_dependency "rubocop", "~> 1.80"
  spec.add_development_dependency "rubocop-minitest", "~> 0.38"
end
