# Diffusers on Ascend NPUs

This image runs Diffusers on Ascend NPUs with PyTorch and torch-npu. It includes
MindIE-SD for applications that opt in to compilation. The image uses the Linux
ARM64 CANN 9.2.1 base for Ascend 950 and Python 3.12. The host must have
compatible Ascend drivers and a container runtime configured to expose the NPU.

Build from the root of the Diffusers checkout.

```sh
docker build --platform linux/arm64 \
  -f docker/diffusers-pytorch-npu/Dockerfile \
  -t diffusers-pytorch-npu .
```

The NPU Docker workflow checks the ARM64 build on pull requests that change
the image, its workflow, or the Diffusers source and packaging files copied
into the build. Scheduled runs on `huggingface/diffusers` main
publish `diffusers/diffusers-pytorch-npu:latest` to Docker Hub. Maintainers can
also publish by enabling the `publish` input on a manual run from main.

If your host uses Ascend Docker Runtime, mount a local Diffusers-format
FLUX.1-dev checkpoint and expose one device. Replace `0` with the host device
assigned to the run. This command assumes [Ascend Docker Runtime 26.3.0 or later](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html#installation-ascend-docker-runtime),
which mounts the host driver metadata. With an older runtime, mount
`/usr/local/Ascend/driver/version.info` and `/etc/ascend_install.info` explicitly.

```sh
docker run --rm --runtime=ascend -e ASCEND_VISIBLE_DEVICES=0 \
  --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" \
  diffusers-pytorch-npu \
  python /opt/diffusers/smoke_test.py /model
```

For hosts without Ascend Docker Runtime, see [manual device mapping](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html#installation-container-without-runtime).
Restrict the device nodes and driver mounts to the assigned card. On 950DT,
include the host-specific UMMU and UDMA device nodes.

The smoke test explicitly compiles the transformer with MindIE-SD and checks
that the backend compiled a graph and the pipeline returned an RGB image. This checks functionality only.
Applications opt in by passing a `MindieSDBackend` instance to `torch.compile`.
Compilation can increase first-request latency and change fixed-seed outputs.

## NPU initialization errors

If `aclInit` reports `507899` and the host kernel log reports
`Conflict open udevid`, the driver has rejected device access from the
container's namespace. `npu-smi` can show no running compute processes while
this conflict persists. Check the device's container assignment with the
host administrator, or use a device that passes a native NPU probe with the
same container mapping.
