# Diffusers on Ascend with MindIE-SD

This image packages Diffusers and the optional MindIE-SD compiler. It uses the
Linux ARM64 CANN 9.2.1 base for Ascend 950 and Python 3.12. The host must have
compatible Ascend drivers and a container runtime configured to expose the NPU.

Build from the root of the Diffusers checkout.

```sh
docker build --platform linux/arm64 \
  -f docker/diffusers-pytorch-npu-mindiesd/Dockerfile \
  -t diffusers-pytorch-npu-mindiesd .
```

If your host uses Ascend Docker Runtime, mount a local Diffusers-format
FLUX.1-dev checkpoint and expose one device. Replace `0` with the host device
assigned to the run.

```sh
docker run --rm --runtime=ascend -e ASCEND_VISIBLE_DEVICES=0 \
  --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" \
  diffusers-pytorch-npu-mindiesd \
  python /opt/diffusers/smoke_test.py /model
```

A host using manual device mappings must expose the assigned device and its
required driver mounts according to its Ascend runtime setup.

The smoke test explicitly compiles the transformer with MindIE-SD and checks
that the backend compiled a graph and the pipeline returned an RGB image.
Applications opt in by passing a `MindieSDBackend` instance to `torch.compile`.
Compilation can increase first-request latency and change fixed-seed outputs.
