# Configurations

```text
config/
  zeroscope/exp1/, exp2/         # paper Experiments 1 and 2 (train*, generate_*)
  cogvideox/exp2/                # paper Experiment 2 (train, generate_*)
  runtime.example.json           # template for runtime.local.json
  comet.example.config           # template for comet.local.config
  data/selection.example.json    # template for tools/prepare_data.py
  local/                         # your own copies (ignored by Git)
```

Pass a YAML with `--config`. Relative paths inside a YAML are resolved from the
backend folder (`backends/zeroscope` or `backends/cogvideox`), because each backend
runs in its own working directory. To change paths or GPUs, copy a YAML to
`config/local/` and edit the copy; absolute paths are the safest there.

Copy `runtime.example.json` to `runtime.local.json` and set the Python executable of
each environment. `main.py` reads `config/runtime.local.json` unless `--runtime` is
given.

Comet logging is switched with the `"comet"` field of the runtime JSON
(`auto`, `on` or `off`). To set the Comet project and workspace, copy
`comet.example.config` to `comet.local.config` and set `"comet_config":
"comet.local.config"` in the runtime JSON; a relative path is resolved from the
folder of the runtime JSON. The API key stays in `COMET_API_KEY` or
`~/.comet.config` and is never written to the run parameters.
