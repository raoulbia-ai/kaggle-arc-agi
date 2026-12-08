#!/bin/bash
# usage: upload_adapter.sh ADAPTER_DIR SLUG   (private Kaggle dataset raoulbiagioni/SLUG; waits until ready)
set -u
ADIR=$1; SLUG=$2; ST=/home/raoulbia/projects-misc/kaggle-arc-agi/local/xgpt/stage_$SLUG
rm -rf "$ST"; mkdir -p "$ST"
cp "$ADIR"/adapter_model.safetensors "$ADIR"/adapter_config.json "$ADIR"/xgpt_train_meta.json "$ST"/
cat > "$ST"/dataset-metadata.json <<META
{"title": "$SLUG", "id": "raoulbiagioni/$SLUG", "licenses": [{"name": "CC0-1.0"}]}
META
sha256sum "$ST"/adapter_model.safetensors
if uvx --from kaggle kaggle datasets status raoulbiagioni/$SLUG >/dev/null 2>&1; then
  uvx --from kaggle kaggle datasets version -p "$ST" -m "xgpt adapter" -q || exit 2
else
  uvx --from kaggle kaggle datasets create -p "$ST" -q || exit 2
fi
for i in $(seq 1 90); do
  s=$(uvx --from kaggle kaggle datasets status raoulbiagioni/$SLUG 2>&1 | tail -1)
  echo "status: $s"; [ "$s" = "ready" ] && { echo UPLOAD-READY; exit 0; }
  sleep 20
done
echo UPLOAD-TIMEOUT; exit 3
