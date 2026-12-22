# The engine with just the libraries it needs. Runs on any distribution: the PC only gives the kernel's amdgpu driver.
#   podman build -t qwen4-engine .
# Weights are not in the image: mount them at /app/models. /app/build keeps heat.bin, the compiled kernels and stored chats.
FROM docker.io/library/debian:trixie-20261218-slim AS build
# AMD's own packages. Their repository keeps past releases, so a build can be repeated: to update, change this version and its -2
ARG ROCM=10.2
ARG ROCM_DEB=10.2.0-2
ADD --chmod=644 https://stable.repo.amd.com/rocm/gpg/packages.gpg /etc/apt/keyrings/amdrocm.asc
RUN echo '090a4bf906822c5eb450ae8024b728b9281f2fccb0304641eb75018e4ec6a6dd  /etc/apt/keyrings/amdrocm.asc' | sha256sum -c -
RUN apt-get update -q && apt-get install -qy --no-install-recommends ca-certificates gcc libc6-dev libstdc++6 make
# unpacked, not installed: their dependencies pull in all of LLVM's tools, 850 MB that nothing here runs
RUN set -eu; echo 'deb [arch=amd64 signed-by=/etc/apt/keyrings/amdrocm.asc] https://stable.repo.amd.com/rocm/core/packages/debian13 stable main' > /etc/apt/sources.list.d/amdrocm.list; \
    apt-get update -q; cd /tmp; for p in runtime base sysdeps; do apt-get download -q "amdrocm-$p$ROCM=$ROCM_DEB"; done; \
    for f in ./amdrocm-*.deb; do dpkg-deb -x "$f" /; done; ln -s "core-$ROCM" /opt/rocm/current
WORKDIR /app
COPY Makefile ./
COPY src src
RUN make -j"$(nproc)"
# the engine, HIP, its compiler and what those two load from /opt/rocm; the C and C++ libraries come from the final image
RUN set -eu; r=/rootfs; L=/opt/rocm/core-$ROCM/lib; mkdir -p $r/app/bin $r/app/src $r/app/build $r/app/models; \
    cp build/qwen4 $r/app/bin/; cp src/kernels.hip src/args.h $r/app/src/; \
    ldd $L/libamdhip64.so.7 $L/libamd_comgr.so.3 > /tmp/ldd; ! grep 'not found' /tmp/ldd; \
    { echo $L/libamdhip64.so.7; echo $L/libamd_comgr.so.3; awk '$3 ~ "^/opt/rocm" {print $3}' /tmp/ldd; } | xargs realpath -s | sort -u | xargs cp -L --parents -t $r; \
    cp --parents $L/rocm_sysdeps/share/libdrm/amdgpu.ids $r; cp -P /opt/rocm/current $r/opt/rocm/; chown 1000:1000 $r/app/build

# Debian 13 with only the C and C++ libraries, no shell
FROM gcr.io/distroless/cc-debian13@sha256:7d9d37ebbddc10111351360e84442a5589abc1f08e4650936f801fb49eb42b1c
COPY --from=build /rootfs /
ENV LD_LIBRARY_PATH=/opt/rocm/current/lib
USER 1000:1000
WORKDIR /app
VOLUME /app/build
EXPOSE 9932
# SIGTERM saves the chats, which can take a few seconds
STOPSIGNAL SIGTERM
ENTRYPOINT ["/app/bin/qwen4"]
CMD ["--host", "0.0.0.0"]
