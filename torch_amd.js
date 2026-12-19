// Unified Windows + Linux AMD ROCm installer (TheRock stable multi-arch index).
// Triggered from install.js / update_deps.js whenever gpu === 'amd' on Windows
// or Linux.
//
// Torch + torchvision + torchaudio come from AMD's stable multi-arch index:
//   https://stable.repo.amd.com/rocm/whl-next/
// Every individual [device-gfxXXXX] extra pulls both its target kernels and its
// shared family pack (e.g. amd-torch-device-gfx110x / gfx12-0) plus rocm[libraries]
// automatically — no --pre, no UV_SKIP_WHEEL_FILENAME_CHECK, and no separate
// Linux rocm7.2 branch or HSA_OVERRIDE_GFX_VERSION workaround needed.
//
// Detection: prefers Pinokio's `gpu_target`; if empty (e.g. GPU busy on Windows
// or Linux without system ROCm), falls back to AMD's `rocm-bootstrap` via an
// ephemeral `uv run` (~20ms cached, zero venv pollution). Unknown identity
// prints a warning and installs NOTHING so an existing ROCm env is never clobbered.
const gfx = "(gpu_target || local.gfx || '').toLowerCase()"
const rocmSupported =
  `((platform === 'win32' || platform === 'linux') && /^gfx(101[0-2]|103[0-6]|110[0-3]|115[0-3]|120[01]|1250)$/.test(${gfx}))` +
  ` || (platform === 'linux' && /^gfx(908|90a|942|950)$/.test(${gfx}))`

module.exports = {
  run: [
    // Fallback probe ONLY when Pinokio's gpu_target is unavailable
    {
      when: "{{(platform === 'win32' || platform === 'linux') && !gpu_target}}",
      method: "shell.run",
      params: {
        message: "uv run --no-project --with rocm-bootstrap rocm-bootstrap-detect --unique",
        on: [{ event: "/(gfx[0-9a-f]{3,4})/i", done: true }]
      }
    },
    {
      method: "local.set",
      params: {
        gfx: "{{input && input.event && input.event[1] ? input.event[1].toLowerCase() : ''}}"
      }
    },

    // Unified Windows & Linux AMD ROCm (RDNA1-RDNA4 on Win/Linux; CDNA on Linux)
    {
      when: `{{${rocmSupported}}}`,
      method: "shell.run",
      params: {
        bluefairy: "off",
        venv_python: "{{args && args.venv_python ? args.venv_python : null}}",
        venv: "{{args && args.venv ? args.venv : null}}",
        path: "{{args && args.path ? args.path : '.'}}",
        message: [
          `echo [torch_amd] ROCm ({{platform}}) — {{${gfx}}} from stable.repo.amd.com`,
          "uv pip uninstall torch-directml rocm-sdk-devel",
          `uv pip install -U --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio "torch[device-{{${gfx}}}]" "torchvision[device-{{${gfx}}}]" torchaudio --index-url https://stable.repo.amd.com/rocm/whl-next/`
        ]
      }
    },

    // Windows Triton companion for torch.compile (--compile); Linux triton comes
    // as a torch wheel dependency from the ROCm index.
    {
      when: `{{platform === 'win32' && (${rocmSupported})}}`,
      method: "shell.run",
      params: {
        bluefairy: "off",
        venv_python: "{{args && args.venv_python ? args.venv_python : null}}",
        venv: "{{args && args.venv ? args.venv : null}}",
        path: "{{args && args.path ? args.path : '.'}}",
        message: "uv pip install -U triton-windows"
      }
    },

    // Positively identified unsupported AMD GPU (e.g. Vega/GCN) -> CPU fallback
    {
      when: `{{Boolean(${gfx}) && !(${rocmSupported})}}`,
      method: "shell.run",
      params: {
        venv_python: "{{args && args.venv_python ? args.venv_python : null}}",
        venv: "{{args && args.venv ? args.venv : null}}",
        path: "{{args && args.path ? args.path : '.'}}",
        message: [
          `echo [torch_amd] AMD {{${gfx}}} is not supported by ROCm multi-arch wheels — installing CPU torch`,
          "uv pip install -U --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu"
        ]
      }
    },

    // Unknown identity — GPU detection unavailable; install NOTHING to protect existing ROCm env
    {
      when: `{{!(${gfx})}}`,
      method: "shell.run",
      params: {
        message: [
          "echo [torch_amd] WARNING: AMD GPU detected but gfx target unavailable — skipping torch install to protect existing environment.",
          "echo [torch_amd] Windows: verify Adrenalin driver / clinfo and re-run with GPU idle. Linux: check /dev/kfd permissions."
        ]
      }
    },

    // Sanity check — torch + HIP + GPU visible
    {
      when: `{{${rocmSupported}}}`,
      method: "shell.run",
      params: {
        venv: "{{args && args.venv ? args.venv : null}}",
        path: "{{args && args.path ? args.path : '.'}}",
        message: "python -c \"import torch; print('[torch_amd] PyTorch:', torch.__version__, '| ROCm avail:', torch.cuda.is_available(), '| HIP:', torch.version.hip, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')\""
      }
    }
  ]
}
