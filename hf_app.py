import importlib.util
import os
from pathlib import Path
import gradio as gr
import spaces
import uvicorn

os.environ["DB_BACKEND"] = "duckdb"
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")


@spaces.GPU
def _zerogpu_ping(x: str) -> str:
    return x


# Trigger ZeroGPU's startup registration hook on a local loopback port
with gr.Blocks() as _hook_demo:
    _inp = gr.Textbox()
    _btn = gr.Button("Ping")
    _btn.click(_zerogpu_ping, inputs=_inp, outputs=_inp)

_hook_demo.launch(
    server_name="127.0.0.1",
    server_port=7861,
    prevent_thread_lock=True,
    ssr_mode=False,
)

# Load and serve StaySense AI (FastAPI + dark-mode UI) on port 7860
api_path = Path(__file__).resolve().parent / "app" / "api.py"
spec = importlib.util.spec_from_file_location("staysense_api", api_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

if __name__ == "__main__":
    uvicorn.run(mod.app, host="0.0.0.0", port=7860)