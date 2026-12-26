# stable-diffusion.cpp (sd.cpp) txt2img server for on-demand newsroom illustrations.
# Uses official upstream release binary (no source compile).
FROM ubuntu:24.04

ARG SDCPP_RELEASE=master-1307-0a45f1e
ARG SDCPP_ASSET=sd-master-0a45f1e-bin-Linux-Ubuntu-24.04-x86_64.zip
ARG SDCPP_URL=https://github.com/leejet/stable-diffusion.cpp/releases/download/${SDCPP_RELEASE}/${SDCPP_ASSET}

ENV LD_LIBRARY_PATH=/opt/sd.cpp

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates unzip libgomp1 libssl3 libzstd1 \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fL "${SDCPP_URL}" -o /tmp/sd.zip \
    && mkdir -p /opt/sd.cpp \
    && unzip -q /tmp/sd.zip -d /opt/sd.cpp \
    && rm /tmp/sd.zip \
    && chmod +x /opt/sd.cpp/sd-server \
    && ln -s /opt/sd.cpp/sd-server /usr/local/bin/sd-server \
    && groupadd -r sduser && useradd -m -r -g sduser sduser

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

USER sduser
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
