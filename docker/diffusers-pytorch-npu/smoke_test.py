import argparse
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Generate one FLUX.1 image with MindIE-SD on an Ascend NPU.")
    parser.add_argument("model", type=Path, help="Local directory for a Diffusers-format FLUX.1-dev checkpoint")
    parser.add_argument("--device", default="npu:0", help="Visible NPU device to use")
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error(f"model directory does not exist: {args.model}")

    device_match = re.fullmatch(r"npu:([0-9]{1,3})", args.device)
    if device_match is None:
        parser.error("--device must be an indexed NPU device, for example npu:0")

    device_index = int(device_match[1])
    try:
        import torch
        import torch_npu  # noqa: F401 - registers the NPU device

        count = torch.npu.device_count()
        if device_index >= count:
            raise RuntimeError(f"{args.device} is unavailable ({count} visible NPUs)")
        device = torch.device("npu", device_index)
        if device.index != device_index:
            raise RuntimeError(f"PyTorch cannot represent the ordinal in {args.device}")
        torch.npu.set_device(device)
    except (ImportError, RuntimeError) as error:
        raise RuntimeError(
            f"Cannot initialize {args.device}. Check the host driver and the container's NPU device mapping."
        ) from error

    from mindiesd.compilation import CompilationConfig, MindieSDBackend

    from diffusers import FluxPipeline

    pipe = FluxPipeline.from_pretrained(
        str(args.model), dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
    ).to(device)
    pipe.transformer.set_attention_backend("_native_npu")

    CompilationConfig.backend_mode = "default"
    backend = MindieSDBackend()
    compile_calls = 0

    def compile_with_mindie(graph, inputs):
        nonlocal compile_calls
        compiled_graph = backend(graph, inputs)
        compile_calls += 1
        return compiled_graph

    pipe.transformer = torch.compile(pipe.transformer, backend=compile_with_mindie)
    image = pipe(
        "A red bicycle against a blue wall",
        height=512,
        width=512,
        num_inference_steps=4,
        generator=torch.Generator().manual_seed(42),
    ).images[0]
    torch.npu.synchronize(device)

    if compile_calls == 0:
        raise RuntimeError("MindIE-SD did not compile a graph")
    if image.size != (512, 512) or image.mode != "RGB":
        raise RuntimeError(f"Expected a 512x512 RGB image, got {image.size} {image.mode}")
    print(f"Generated a 512x512 RGB image with MindIE-SD ({compile_calls} compiled graphs).")


if __name__ == "__main__":
    main()
