FROM swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.1-950-openeuler24.03-py3.12-devel@sha256:3e8dff4f9c3c03c7ee5524c867ec5d335b2196623158c3adf7ed4912eb711c8c
LABEL maintainer="Hugging Face"
LABEL repository="diffusers"

ENV PYTHONDONTWRITEBYTECODE=1
ENV PATH="/opt/venv/bin:${PATH}"

ARG PIP_INDEX_URL=https://pypi.org/simple

COPY docker/diffusers-pytorch-npu-mindiesd/requirements.txt /tmp/requirements.txt
# The base image exports CANN's Python modules through PYTHONPATH for runtime.
RUN python -E -m venv /opt/venv \
    && python -E -m pip install --no-cache-dir -r /tmp/requirements.txt

COPY LICENSE MANIFEST.in README.md pyproject.toml setup.py /tmp/diffusers/
COPY src /tmp/diffusers/src
RUN python -E -m pip install --no-cache-dir -c /tmp/requirements.txt /tmp/diffusers \
    && python -E -m pip check \
    && rm -r /tmp/diffusers /tmp/requirements.txt

COPY docker/diffusers-pytorch-npu-mindiesd/smoke_test.py /opt/diffusers/smoke_test.py
CMD ["/bin/bash"]
