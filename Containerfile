# The engine with just the libraries it needs. ROCm comes from a dated copy of Arch's packages, so a build can be repeated.
#   podman build -t qwen4-engine .
# Weights are not in the image: mount them at /app/models. /app/build keeps heat.bin, the compiled kernels and stored chats.
FROM docker.io/library/archlinux:base-20261220.0.641360 AS build
RUN echo 'Server = https://archive.archlinux.org/repos/2026/12/20/$repo/os/$arch' > /etc/pacman.d/mirrorlist \
 && pacman -Syu --noconfirm --needed gcc make libdrm libelf numactl fmt google-glog gflags libedit libxml2 \
 # without their dependencies: those pull in all of LLVM's tools, 2 GB that nothing here runs
 && pacman -Sdd --noconfirm rocm-core comgr rocm-llvm-libs hsa-rocr rocprofiler-register hip-runtime-amd
WORKDIR /app
COPY Makefile ./
COPY src src
RUN make -j"$(nproc)"
# the engine, HIP and everything they load, at the paths they have here
RUN set -eu; root=/rootfs; mkdir -p $root/app/bin $root/app/src $root/app/build $root/app/models $root/etc $root/tmp $root/usr/lib $root/usr/share/libdrm; \
    ln -s usr/lib $root/lib; ln -s usr/lib $root/lib64; ln -s lib $root/usr/lib64; \
    cp build/qwen4 $root/app/bin/; cp src/kernels.hip src/args.h $root/app/src/; \
    ldd build/qwen4 /opt/rocm/lib/libamdhip64.so.7 /opt/rocm/lib/libamd_comgr.so.3 > /tmp/ldd; ! grep 'not found' /tmp/ldd; \
    { echo /opt/rocm/lib/libamdhip64.so.7; echo /opt/rocm/lib/libamd_comgr.so.3; echo /usr/lib/ld-linux-x86-64.so.2; awk '$3 ~ /^\// {print $3}' /tmp/ldd; } | sort -u | \
    while read -r f; do mkdir -p "$root$(dirname "$f")"; cp -L "$f" "$root$f"; done; \
    cp /usr/share/libdrm/amdgpu.ids $root/usr/share/libdrm/; \
    cp -r /etc/ld.so.conf /etc/ld.so.conf.d $root/etc/; echo /opt/rocm/lib > $root/etc/ld.so.conf.d/rocm.conf; echo /opt/rocm/lib/llvm/lib >> $root/etc/ld.so.conf.d/rocm.conf; ldconfig -r $root; \
    echo 'qwen4:x:1000:1000::/tmp:/sbin/nologin' > $root/etc/passwd; echo 'qwen4:x:1000:' > $root/etc/group; \
    chmod 1777 $root/tmp; chown 1000:1000 $root/app/build

FROM scratch
COPY --from=build /rootfs /
USER 1000:1000
WORKDIR /app
VOLUME /app/build
EXPOSE 9932
# SIGTERM saves the chats, which can take a few seconds
STOPSIGNAL SIGTERM
ENTRYPOINT ["/app/bin/qwen4"]
CMD ["--host", "0.0.0.0"]
