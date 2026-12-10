FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1

ARG APT_MIRROR=""
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG TORCH_INDEX_URL=""

# Minimal sandbox tools + OpenMP (lightgbm/torch) + plotting fonts
RUN if [ -n "${APT_MIRROR}" ] && [ -f /etc/apt/sources.list.d/debian.sources ]; then \
      sed -i "s|http://deb.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi \
    && apt-get update && apt-get install -y --no-install-recommends \
    bash \
    ca-certificates \
    curl \
    fonts-dejavu-core \
    git \
    jq \
    libgomp1 \
    procps \
    tmux \
    && rm -rf /var/lib/apt/lists/*

# Unified LLM Time-Series Runtime:
# - Data & Signal Analysis: numpy, pandas, pyarrow, scipy, statsmodels, scikit-learn, lightgbm
# - Plotting & Visual Inspection: matplotlib, seaborn, pillow
# - Deep Learning / GPU Runtime: torch (override TORCH_INDEX_URL e.g. cu124 for older host drivers)
RUN pip install --index-url "${PIP_INDEX_URL}" \
    "numpy>=1.26" \
    "pandas>=2.2" \
    "pyarrow>=15.0" \
    "scipy>=1.12" \
    "statsmodels>=0.14" \
    "scikit-learn>=1.4" \
    "lightgbm>=4.3" \
    "matplotlib>=3.8" \
    "seaborn>=0.13" \
    "pillow>=10.0" \
    "pyyaml>=6.0" \
    && if [ -n "${TORCH_INDEX_URL}" ]; then \
         pip install --index-url "${TORCH_INDEX_URL}" torch; \
       else \
         pip install --index-url "${PIP_INDEX_URL}" torch; \
       fi

# Dedicated non-root users:
# - agent (UID 1000): sandbox working user
# - evalworker (UID 62000): privilege-dropped worker for ts-code verifier
RUN useradd -m -u 1000 -s /bin/bash agent \
    && useradd -M -u 62000 -s /usr/sbin/nologin evalworker

# Install gymts core SDK & deterministic verifiers into read-only /opt/gymts
COPY pyproject.toml README.md /opt/gymts/
COPY src /opt/gymts/src
RUN pip install --no-deps --no-build-isolation /opt/gymts \
    && chmod -R a-w /opt/gymts

WORKDIR /workspace
