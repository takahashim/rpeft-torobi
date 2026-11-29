# frozen_string_literal: true

source "https://rubygems.org"

gemspec

# What this is built on, from GitHub until what it needs is released:
# - rpeft: its backend seam (RPEFT.backend=), as of 0.5.0
# - torobi: Session#import_adapter!, the files a merged decoder carries, trainable tokens and
#   export_model!(dtype:), and checkpoint!(light:)
# - opokay: Opokay::Worker, `opokay convert` and `--lora` (the gem is in the ruby/ directory)
gem "opokay", github: "takahashim/opokay", glob: "ruby/*.gemspec"
gem "rpeft", github: "koic/rpeft"
gem "torobi", github: "takahashim/torobi"

# rpeft asks for these (PyCall is loaded only when its Python backend is first used, which
# this never does), so they are installed and not loaded.
gem "fiddle"
gem "pycall", "~> 1.5"
