#!/usr/bin/env bash
# Exercise checkout selection offline. Stop at the first Python invocation.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -r -- "$tmp"' EXIT
export HOME="$tmp" PATH="$tmp/.local/bin:$PATH"
mkdir -p "$HOME/.local/bin" "$tmp/standalone"
cp "$root/install_openpi_env.sh" "$tmp/standalone/"
cat > "$HOME/.local/bin/git" <<'MOCK'
#!/usr/bin/env bash
set -eu
[[ "$*" == "clone https://github.com/INCEPTIONwang/PolicyTrim.git $HOME/standalone/PolicyTrim" ]]
mkdir "$3"
cp "$HOME/standalone/install_openpi_env.sh" "$3/"
mkdir -p "$3/requirements" "$3/examples/embodiment"
mkdir -p "$3/rlinf/envs/maniskill"
touch "$3/pyproject.toml" "$3/rlinf/envs/maniskill/__init__.py"
touch "$3/requirements/install.sh" "$3/examples/embodiment/run_embodiment.sh"
MOCK
printf '%s\n' '#!/bin/bash' 'pwd > "$HOME/selected"' 'exit 42' > "$HOME/.local/bin/python3"
cp "$HOME/.local/bin/python3" "$HOME/.local/bin/uv"
chmod +x "$HOME"/.local/bin/*
cd "$tmp"
check_root() {
  local status=0
  : > "$HOME/selected"
  bash "$1/install_openpi_env.sh" || status=$?
  [[ $status == 42 && "$(cat "$HOME/selected")" == "$2" ]]
}
check_root "$tmp/standalone" "$tmp/standalone/PolicyTrim"
check_root "$tmp/standalone" "$tmp/standalone/PolicyTrim"
check_root "$tmp/standalone/PolicyTrim" "$tmp/standalone/PolicyTrim"
[[ ! -e "$tmp/standalone/PolicyTrim/PolicyTrim" ]]

# A partial checkout must fail before downloads or a nested clone.
repo="$tmp/standalone/PolicyTrim"
unlink "$repo/requirements/install.sh"
for dir in "$tmp/standalone" "$repo"; do
  if bash "$dir/install_openpi_env.sh" > "$tmp/check.log" 2>&1; then
    exit 1
  fi
  grep -Fq "missing $repo/requirements/install.sh" "$tmp/check.log"
done
[[ ! -e "$repo/PolicyTrim" ]]

mkdir -p "$HOME/.cache/openpi/big_vision"
echo test > "$HOME/.cache/openpi/big_vision/paligemma_tokenizer.model"
printf '#!/bin/bash\nexit 1\n' > "$HOME/.local/bin/hf"
chmod +x "$HOME/.local/bin/hf"
bash "$root/requirements/embodied/download_assets.sh" --assets openpi
