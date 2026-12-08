#!/usr/bin/env bash
# PRD v2 R5.5: nothing in the live pipeline may import from legacy/.
# Cheap enough to run before any commit; catches a retired module creeping back.
set -u
cd "$(dirname "$0")/.." || exit 1
# --exclude: this script names the retired modules in its own patterns, so
# without it the check matches ITSELF and always fails. Same self-match bug
# as the overnight watcher that pgrep'd its own command line.
hits=$(grep -rn --include=*.py --include=*.sh \
  --exclude=verify_no_legacy_imports.sh \
  -e 'from legacy' -e 'import legacy' \
  -e 'from \.selector' -e 'from \.paired_probe' -e 'from \.experiment' -e 'from \.baseline_agent' \
  -e 'arc_action_economy\.selector' -e 'arc_action_economy\.paired_probe' \
  -e 'arc_action_economy\.experiment' -e 'arc_action_economy\.baseline_agent' \
  src scripts submission 2>/dev/null | grep -v '^\s*#')
if [ -n "$hits" ]; then
  echo "FAIL - live code imports retired modules:"; echo "$hits"; exit 1
fi
echo "OK - no live code imports from legacy/ (R5.5)"
