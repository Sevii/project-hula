"""Standalone navigation pilot. No changes to the release family registry."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / "outputs"
TOKENIZER = ROOT / "data/lua_sft/tokenizer.json"
TOKENIZER_SHA = "de37056106f0516cc6233a49e0c1029c9f17b55be51486ea8f914774f9d2a16d"
PATH_A = (
    ROOT / "runs/trapdoor24/trapdoor24_1B_loop_fuel_release_v1_pathA/ckpt_final_ema.pt"
)
PATH_A_SHA = "13a018d1a581c0a1501a92d2cb73244f0b36a5f6cbc4a019c12c04ccde58f884"
