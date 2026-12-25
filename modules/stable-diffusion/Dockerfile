# stable-diffusion.cpp (sd.cpp) txt2img server for on-demand newsroom illustrations.
# Pinned to the commit benchmarked on the deployment host (SDXL-Turbo Q4_0 GGUF,
# 512x512, 4 steps): ~44s/image at 6 threads under load.
FROM debian:bookworm-slim AS builder

ARG SDCPP_COMMIT=682da3a5331d58b9b2a42e5374cfef77227441b7

RUN apt-get update \
    && apt-get install -y --no-install-recommends git cmake g++ make libcurl4-openssl-dev libssl-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git clone --recurse-submodules --shallow-submodules https://github.com/leejet/stable-diffusion.cpp.git . \
    && git checkout "${SDCPP_COMMIT}" \
    && git submodule update --init --recursive \
    && cmake -B build -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_SERVER=ON \
    && cmake --build build -j "$(nproc)" --target sd-server

FROM debian:bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates libgomp1 libssl3 libzstd1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -r sduser && useradd -m -r -g sduser sduser

COPY --from=builder /src/build/bin/sd-server /usr/local/bin/sd-server
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

USER sduser
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
