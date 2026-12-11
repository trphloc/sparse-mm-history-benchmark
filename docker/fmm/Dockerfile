# syntax=docker/dockerfile:1
# FMM (Yang & Gidófalvi 2018, github.com/cyang-kth/fmm, Apache-2.0) with its Python binding, plus
# the Python environment of this repo, so the runner can call FMM/STMATCH in-process.
#
#   docker build -t hmm-hist-fmm -f docker/fmm/Dockerfile .
#   docker run --rm -v "$PWD":/work -w /work hmm-hist-fmm python scripts/... (see README.md)
#
# The repo is mounted at /work at run time; only pyproject.toml/uv.lock are copied here, to
# install the same locked dependency versions as the host (.venv is not used inside).
FROM ubuntu:24.04
ARG FMM_COMMIT=19ef34e
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates swig python3-dev \
      libboost-dev libboost-serialization-dev libgdal-dev gdal-bin \
      libssl-dev libbz2-dev libexpat1-dev libomp-dev \
    && rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/cyang-kth/fmm /fmm && cd /fmm && git checkout ${FMM_COMMIT}
# FMM's python/CMakeLists.txt asks `python` + distutils (gone in Python 3.12) for the
# site-packages folder; point it at a fixed folder instead.
RUN python3 - <<'EOF'
from pathlib import Path
p = Path("/fmm/python/CMakeLists.txt")
s = p.read_text()
i = s.index("execute_process(")
j = s.index(")", s.index("OUTPUT_STRIP_TRAILING_WHITESPACE")) + 1
p.write_text(s[:i] + 'set(PYTHON_SITE_PACKAGES "/opt/fmmpy")' + s[j:])
EOF
# Boost 1.83 (Ubuntu 24.04) needs C++14; FMM pins C++11. GDAL 3.8 returns a const spatial
# reference where FMM declares a mutable pointer (only read): declare it const.
# UBODT row estimate reads the file size into an int: a file over 2 GiB overflows (Porto 7.3 GB
# -> negative) and the hash table gets the smallest bucket count (5003), making each lookup scan
# ~52,000 records. Use long (speed only; lookups return the same records).
RUN sed -i 's/set(CMAKE_CXX_STANDARD 11)/set(CMAKE_CXX_STANDARD 14)/' /fmm/CMakeLists.txt \
    && sed -i 's/  OGRSpatialReference \*ogrsr = /  const OGRSpatialReference *ogrsr = /' /fmm/src/network/network.cpp \
    && grep -q 'const OGRSpatialReference \*ogrsr' /fmm/src/network/network.cpp \
    && sed -i 's/    int file_bytes = stat_buf.st_size;/    long file_bytes = stat_buf.st_size;/' /fmm/src/mm/fmm/ubodt.cpp \
    && grep -q 'long file_bytes = stat_buf.st_size;' /fmm/src/mm/fmm/ubodt.cpp
RUN mkdir -p /fmm/build /opt/fmmpy && cd /fmm/build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j"$(nproc)" && make install && ldconfig \
    && python3 -c "import sys; sys.path.insert(0, '/opt/fmmpy'); import fmm; print('fmm ok')"
COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /bin/uv
# the venv uses the system Python 3.12 that the FMM binding was compiled against
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock /tmp/proj/
RUN cd /tmp/proj && uv sync --frozen --no-install-project --python /usr/bin/python3.12
ENV PATH=/opt/venv/bin:$PATH PYTHONPATH=/work/src:/opt/fmmpy
RUN git config --system --add safe.directory /work
WORKDIR /work
