FROM rockylinux:8
RUN dnf install -y python39 python39-pip git wget gcc gcc-c++ make openssl-devel procps-ng && dnf clean all
WORKDIR /workspace
RUN ARCH=$(uname -m) && \
    wget -q https://github.com/Kitware/CMake/releases/download/v3.22.0/cmake-3.22.0-linux-${ARCH}.tar.gz && \
    tar -xzf cmake-3.22.0-linux-${ARCH}.tar.gz -C /opt && \
    ln -s /opt/cmake-3.22.0-linux-${ARCH}/bin/* /usr/local/bin/ && \
    rm cmake-3.22.0-linux-${ARCH}.tar.gz
RUN pip3.9 install conan==1.57.0
