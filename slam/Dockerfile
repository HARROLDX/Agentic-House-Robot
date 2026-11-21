FROM ros:noetic-ros-base-focal
SHELL ["/bin/bash","-o","pipefail","-c"]
RUN apt-get -o Acquire::Retries=2 update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ros-noetic-pcl-ros ros-noetic-eigen-conversions ros-noetic-tf ros-noetic-gtsam python3-zmq libomp-dev && rm -rf /var/lib/apt/lists/*
RUN apt-get update && apt-get install -y --no-install-recommends libtbb-dev libopencv-dev libceres-dev && rm -rf /var/lib/apt/lists/*
