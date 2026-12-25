FROM vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56

LABEL io.flagos.infergen.revision="0b5f4edb284b2190dfa48a65768ed8412591687e" \
      io.flagos.infergen.distribution="Local evaluation only; no public redistribution without permission"
WORKDIR /opt/fl-serving
COPY infergen/ /opt/infergen/infergen/
COPY adapter/ /opt/fl-serving/adapter/
RUN python3 -m pip install --no-index --no-deps --no-build-isolation /opt/fl-serving/adapter
COPY model-lock.json serve.py ./
ENV PYTHONPATH=/opt/infergen HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    USE_HUB_KERNELS=NO VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
    VLLM_PLUGINS=fl_infergen_minicpm5 FUSIONS=0
EXPOSE 8000
ENTRYPOINT ["python3", "/opt/fl-serving/serve.py"]
CMD []
