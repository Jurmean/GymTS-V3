"""Harbor DockerEnvironment plugin for registry-mirror hosts (e.g. China lab servers).

Uses Harbor's official custom environment plugin mechanism (`--env module:Class`)
without modifying Harbor source code or restarting the host Docker daemon.
Preserves exact upstream SHA256 image digests while pulling Harbor's egress-control
probe/sidecar base images through a configurable mirror prefix.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from harbor.environments.docker.docker import DockerEnvironment
from harbor.environments.docker.utils import (
    default_docker_platform,
    ensure_docker_image_built,
)


_MIRROR_PREFIX = os.environ.get("GYMTS_DOCKER_MIRROR", "docker.1panel.live").rstrip("/")


class MirrorDockerEnvironment(DockerEnvironment):
    """DockerEnvironment subclass that routes Harbor egress base images via a mirror."""

    _EGRESS_CONTROL_KERNEL_PROBE_IMAGE = (
        f"{_MIRROR_PREFIX}/library/alpine:3.23.4"
        "@sha256:5b10f432ef3da1b8d4c7eb6c487f2f5a8f096bc91145e68878dd4a5019afde11"
    )

    async def _ensure_egress_control_sidecar_image_built(self) -> None:
        src_ctx = self._EGRESS_CONTROL_SIDECAR_CONTEXT_PATH
        with tempfile.TemporaryDirectory(prefix="gymts_egress_ctx_") as tmp:
            dst_ctx = Path(tmp) / "ctx"
            shutil.copytree(src_ctx, dst_ctx)
            df_path = dst_ctx / "Dockerfile"
            df_text = df_path.read_text(encoding="utf-8")
            df_text = df_text.replace("FROM gogost/gost:", f"FROM {_MIRROR_PREFIX}/gogost/gost:")
            df_path.write_text(df_text, encoding="utf-8")

            self._env_vars.egress_control_sidecar_image_name = (
                await ensure_docker_image_built(
                    docker_name=self._EGRESS_CONTROL_SIDECAR_DOCKER_NAME,
                    docker_build_context=dst_ctx,
                    dockerfile_path=df_path,
                    build_args={},
                    platform=await default_docker_platform(),
                    logger=self.logger,
                )
            )
