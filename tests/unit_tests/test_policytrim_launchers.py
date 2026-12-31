"""Exercise the numbered launchers with Hydra, without starting training."""

import subprocess
from pathlib import Path

import hydra
import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
EMBODIED = ROOT / "examples/embodiment"
LAUNCHERS = sorted(ROOT.glob("run_[0-9]*.sh"))


@pytest.mark.parametrize("launcher", LAUNCHERS, ids=lambda path: path.stem)
def test_training_entrypoint(launcher, tmp_path, monkeypatch):
    """Capture the real Bash arguments and check the default eight-GPU layout."""
    work = tmp_path / "PolicyTrim"
    entry = work / "examples/embodiment/run_embodiment.sh"
    entry.parent.mkdir(parents=True)
    entry.write_bytes((EMBODIED / entry.name).read_bytes())
    script = work / launcher.name
    script.write_bytes(launcher.read_bytes())
    index = int(script.name.split("_")[1])
    venv = (
        "openpi-venv"
        if index < 5
        else "openpi-meta"
        if index == 5
        else "openvlaoft-venv"
    )
    bin_dir = work / venv / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "activate").write_text('export PATH="$PWD/' + venv + '/bin:$PATH"\n')
    python = bin_dir / "python"
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$PWD/args"\nexit 42\n')
    python.chmod(0o755)
    result = subprocess.run(["bash", str(script)], cwd=tmp_path, check=False)
    assert result.returncode == 42  # tee must propagate training failures
    args = (work / "args").read_text().splitlines()
    assert args[0] == str(entry.parent / "train_embodied_agent.py")
    assert args[1:4] == ["--config-path", f"{entry.parent}/config/", "--config-name"]
    monkeypatch.setenv("EMBODIED_PATH", str(EMBODIED))
    monkeypatch.setenv("REPO_PATH", str(ROOT))
    with hydra.initialize_config_dir(
        config_dir=str(EMBODIED / "config"), version_base="1.1"
    ):
        cfg = hydra.compose(config_name=args[4], overrides=args[5:])
    OmegaConf.resolve(cfg)
    assert cfg.actor.model.model_path == cfg.rollout.model.model_path
    model = Path(cfg.actor.model.model_path).name
    assert (
        f'download_model "RLinf/{model}"'
        in (ROOT / "install_openpi_env.sh").read_text()
    )
    if model == "RLinf-OpenVLAOFT-LIBERO-130":
        assert cfg.actor.model.unnorm_key == "libero_130_no_noops_trajall"
    first, last = map(int, cfg.cluster.component_placement.env.split("-"))
    workers = (last - first + 1) * cfg.rollout.pipeline_stage_num
    assert cfg.env.train.total_num_envs % (workers * cfg.algorithm.group_size) == 0
    chunk = cfg.actor.model.num_action_chunks
    assert cfg.env.train.max_steps_per_rollout_epoch % chunk == 0
    for horizon in cfg.rollout.action_horizons_pattern:
        assert 0 < horizon <= cfg.rollout.plan_horizon and horizon % chunk == 0
