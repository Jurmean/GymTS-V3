FROM gymts-runtime:v1

COPY data/ /data/
RUN chmod -R a-w /data && mkdir -p /workspace/plots && chown -R agent:agent /workspace
WORKDIR /workspace
