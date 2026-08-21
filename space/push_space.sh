#!/usr/bin/env bash
# Create and push the Hugging Face Space. Run from the repository root.
set -euo pipefail
SPACE="ppokhrel2109/besstie-dialect-classifier"
TMP=$(mktemp -d)
python -c "
from huggingface_hub import HfApi
HfApi().create_repo('$SPACE', repo_type='space', space_sdk='docker', exist_ok=True)
print('space ready: https://huggingface.co/spaces/$SPACE')
"
git clone "https://huggingface.co/spaces/$SPACE" "$TMP"
cp space/app.py space/requirements.txt space/README.md space/Dockerfile "$TMP/"
cd "$TMP"
git add -A && git commit -m "Deploy BESSTIE dialect classifier" && git push
echo "live at: https://huggingface.co/spaces/$SPACE"
