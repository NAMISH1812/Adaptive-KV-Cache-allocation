#!/usr/bin/env bash
#
# Print (but do not run) the recommended WSL Ubuntu setup for the vLLM
# benchmark.  System changes are intentionally left to the operator.
set -eu

cat <<'EOF'
WSL Ubuntu bootstrap for the Adaptive KV Cache benchmark

This script is documentation only; it does not run apt, install packages, or
change WSL. Review and run the commands below manually in WSL Ubuntu.

  sudo apt update
  sudo apt install -y python3-venv python3-pip
  python3 -m venv .venv
  . .venv/bin/activate
  python -m pip install --upgrade pip
  # Install a CUDA-compatible PyTorch wheel for the host from pytorch.org.
  python -m pip install "vllm>=0.6,<0.7"

Verify the NVIDIA driver is visible before starting vLLM:
  nvidia-smi

Then launch the server using configs/vllm.yaml (or the command in README.md).
EOF
