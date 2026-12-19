// Cross-platform PyTorch installer for NVIDIA CUDA, Apple Silicon MPS, and CPU.
// AMD GPUs (Windows & Linux) are routed to torch_amd.js from install.js.
// Note: ProPainter uses standard PyTorch modules (no flash-attn, sageattention, or triton required),
// keeping installation fast and fully compatible with Python 3.13 across platforms.
module.exports = {
  run: [
    // windows nvidia (CUDA 12.8 supports Turing through Blackwell RTX 50-series)
    {
      "when": "{{gpu === 'nvidia' && platform === 'win32'}}",
      "method": "shell.run",
      "params": {
        "venv": "{{args && args.venv ? args.venv : null}}",
        "venv_python": "{{args && args.venv_python ? args.venv_python : null}}",
        "path": "{{args && args.path ? args.path : '.'}}",
        "message": [
          "uv pip install -U --reinstall-package torch --reinstall-package torchvision torch torchvision --index-url https://download.pytorch.org/whl/cu128"
        ]
      }
    },
    // linux nvidia
    {
      "when": "{{gpu === 'nvidia' && platform === 'linux'}}",
      "method": "shell.run",
      "params": {
        "bluefairy": "off",
        "venv": "{{args && args.venv ? args.venv : null}}",
        "venv_python": "{{args && args.venv_python ? args.venv_python : null}}",
        "path": "{{args && args.path ? args.path : '.'}}",
        "message": [
          "uv pip install -U --reinstall-package torch --reinstall-package torchvision torch torchvision --index-url https://download.pytorch.org/whl/cu128"
        ]
      }
    },
    // windows cpu (AMD is handled by torch_amd.js)
    {
      "when": "{{platform === 'win32' && (gpu !== 'nvidia' && gpu !== 'amd')}}",
      "method": "shell.run",
      "params": {
        "venv": "{{args && args.venv ? args.venv : null}}",
        "venv_python": "{{args && args.venv_python ? args.venv_python : null}}",
        "path": "{{args && args.path ? args.path : '.'}}",
        "message": [
          "uv pip install -U --reinstall-package torch --reinstall-package torchvision torch torchvision --index-url https://download.pytorch.org/whl/cpu"
        ]
      }
    },
    // macOS (Apple Silicon MPS or Intel CPU)
    {
      "when": "{{platform === 'darwin'}}",
      "method": "shell.run",
      "params": {
        "venv": "{{args && args.venv ? args.venv : null}}",
        "venv_python": "{{args && args.venv_python ? args.venv_python : null}}",
        "path": "{{args && args.path ? args.path : '.'}}",
        "message": [
          "uv pip install -U --reinstall-package torch --reinstall-package torchvision torch torchvision"
        ]
      }
    },
    // linux cpu (AMD is handled by torch_amd.js)
    {
      "when": "{{platform === 'linux' && (gpu !== 'amd' && gpu !== 'nvidia')}}",
      "method": "shell.run",
      "params": {
        "venv": "{{args && args.venv ? args.venv : null}}",
        "venv_python": "{{args && args.venv_python ? args.venv_python : null}}",
        "path": "{{args && args.path ? args.path : '.'}}",
        "message": [
          "uv pip install -U --reinstall-package torch --reinstall-package torchvision torch torchvision --index-url https://download.pytorch.org/whl/cpu"
        ]
      }
    },
    // Sanity check
    {
      "method": "shell.run",
      "params": {
        "venv": "{{args && args.venv ? args.venv : null}}",
        "path": "{{args && args.path ? args.path : '.'}}",
        "message": "python -c \"import torch; dev='cuda' if torch.cuda.is_available() else ('mps' if hasattr(torch.backends,'mps') and torch.backends.mps.is_available() else 'cpu'); print('[torch] PyTorch:', torch.__version__, '| Device:', dev, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')\""
      }
    }
  ]
}
