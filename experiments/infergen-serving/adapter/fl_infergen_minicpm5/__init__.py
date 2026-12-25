"""Model registry plugin. Discovery/import must not initialize CUDA."""

ARCHITECTURE = "FLInferGenMiniCPM5ForCausalLM"


def register():
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, f"{__name__}.model:{ARCHITECTURE}")
