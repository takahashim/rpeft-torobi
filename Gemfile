# frozen_string_literal: true

source "https://rubygems.org"

gemspec

# The three this is built on, from the checkouts beside it, until what it needs is released:
# - rpeft: its backend seam (RPEFT.backend=), as of 0.5.0
# - torobi: Session#import_adapter! and the files a merged decoder carries, which are on
#   branches not merged yet (../torobi-dev is those, merged, for this to run against)
# - opokay: Opokay::Worker and `opokay convert`
gem "opokay", path: "../opokay-dev/ruby"
gem "rpeft", path: "../rpeft"
gem "torobi", path: "../torobi-dev"

# rpeft asks for these (PyCall is loaded only when its Python backend is first used, which
# this never does), so they are installed and not loaded.
gem "fiddle"
gem "pycall", "~> 1.5"
