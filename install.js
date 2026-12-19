module.exports = {
  requires: {
    bundle: "ai"
  },
  run: [
    // 1. Clone propainter-delogo into app/
    {
      when: "{{!exists('app')}}",
      method: "shell.run",
      params: {
        message: [
          "git clone https://github.com/QuantumWars/propainter-delogo app"
        ]
      }
    },
    // 2. Clone ProPainter into app/third_party/ProPainter (mirrors setup_propainter.sh)
    {
      when: "{{!exists('app/third_party/ProPainter')}}",
      method: "shell.run",
      params: {
        path: "app",
        message: [
          "git clone --depth 1 https://github.com/sczhou/ProPainter.git third_party/ProPainter"
        ]
      }
    },
    // 3. Download ProPainter pretrained weights cross-platform via Pinokio fs.download
    {
      when: "{{!exists('app/third_party/ProPainter/weights/raft-things.pth')}}",
      method: "fs.download",
      params: {
        uri: "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/raft-things.pth",
        dir: "app/third_party/ProPainter/weights"
      }
    },
    {
      when: "{{!exists('app/third_party/ProPainter/weights/recurrent_flow_completion.pth')}}",
      method: "fs.download",
      params: {
        uri: "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/recurrent_flow_completion.pth",
        dir: "app/third_party/ProPainter/weights"
      }
    },
    {
      when: "{{!exists('app/third_party/ProPainter/weights/ProPainter.pth')}}",
      method: "fs.download",
      params: {
        uri: "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/ProPainter.pth",
        dir: "app/third_party/ProPainter/weights"
      }
    },
    // 4. Create venv (Python 3.13) and install propainter-delogo, ProPainter, and Web UI deps
    {
      method: "shell.run",
      params: {
        venv: "env",
        venv_python: "3.13",
        path: "app",
        message: [
          "uv pip install -e .",
          "uv pip install -r third_party/ProPainter/requirements.txt",
          "uv pip install -r ../webui/requirements.txt"
        ]
      }
    },
    // 5. Install hardware-accelerated PyTorch (AMD ROCm via torch_amd.js, NVIDIA/MPS/CPU via torch.js)
    {
      method: "script.start",
      params: {
        uri: "{{gpu === 'amd' ? 'torch_amd.js' : 'torch.js'}}",
        params: {
          venv: "env",
          venv_python: "3.13",
          path: "app"
        }
      }
    }
  ]
}
