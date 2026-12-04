FROM gymts-runtime:v1

COPY data/ /data/
COPY workspace_template/ /workspace/
RUN chmod -R a-w /data && mkdir -p /workspace/solution/artifacts && chown -R agent:agent /workspace
WORKDIR /workspace
