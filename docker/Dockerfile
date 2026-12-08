# SimSentry development image.
# ROS 2 Humble + Gazebo Classic + Nav2 + TurtleBot3.
# Base: official ros:humble-ros-base. The image builds for amd64 only,
# because the tf2 step below installs amd64 packages.
FROM ros:humble-ros-base

ENV DEBIAN_FRONTEND=noninteractive

# --- System deps ---
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Build tools
    python3-pip \
    python3-colcon-common-extensions \
    python3-rosdep \
    python3-vcstool \
    build-essential \
    cmake \
    git \
    curl \
    wget \
    # Gazebo Classic + ROS bridge
    ros-humble-gazebo-ros-pkgs \
    ros-humble-gazebo-ros2-control \
    # Nav2
    ros-humble-navigation2 \
    ros-humble-nav2-bringup \
    # TurtleBot3 simulation
    ros-humble-turtlebot3 \
    ros-humble-turtlebot3-msgs \
    ros-humble-turtlebot3-gazebo \
    ros-humble-turtlebot3-simulations \
    # Visualization (headless tools)
    ros-humble-rviz2 \
    ros-humble-rqt* \
    # Additional ROS tools
    ros-humble-tf2-tools \
    ros-humble-tf-transformations \
    ros-humble-robot-state-publisher \
    ros-humble-joint-state-publisher \
    ros-humble-demo-nodes-cpp \
    # Python dev
    python3-pytest \
    python3-yaml \
    python3-click \
    python3-jinja2 \
    python3-jsonschema \
    # Visualization / recording
    ffmpeg \
    # VNC for occasional GUI debugging
    x11vnc \
    xvfb \
    fluxbox \
    && rm -rf /var/lib/apt/lists/*

# --- tf2 build ---
# Humble's tf2 and tf2_ros 0.25.23 can deadlock a costmap's transform buffer,
# and Nav2 then aborts on stale transforms (ros2/geometry2#990). Install 0.25.22
# from the dated snapshot, check it against the snapshot's checksums, and hold
# it so apt keeps it.
ARG TF2_POOL=http://snapshots.ros.org/humble/2026-08-07/ubuntu/pool/main/r
RUN cd /tmp \
    && curl -fsSLO "${TF2_POOL}/ros-humble-tf2/ros-humble-tf2_0.25.22-1jammy.20260804.152304_amd64.deb" \
    && curl -fsSLO "${TF2_POOL}/ros-humble-tf2-ros/ros-humble-tf2-ros_0.25.22-1jammy.20260804.155840_amd64.deb" \
    && printf '%s\n' \
        "3aef1f35c1f942af54690201dac28657d0d06a46b8c3fd8ac11ce59b81aa4d05  ros-humble-tf2_0.25.22-1jammy.20260804.152304_amd64.deb" \
        "b1b033d02eb09c55f51ab45b887667fa35604ac9e6b34877d9d84e1662e10349  ros-humble-tf2-ros_0.25.22-1jammy.20260804.155840_amd64.deb" \
        | sha256sum -c - \
    && dpkg -i ros-humble-tf2_*.deb ros-humble-tf2-ros_*.deb \
    && apt-mark hold ros-humble-tf2 ros-humble-tf2-ros \
    && rm ros-humble-tf2_*.deb ros-humble-tf2-ros_*.deb

ENV GAZEBO_MODEL_PATH=/opt/ros/humble/share/turtlebot3_gazebo/models:${GAZEBO_MODEL_PATH}

# --- Python packages for SimSentry ---
RUN pip3 install --upgrade pip setuptools wheel
RUN pip3 install --no-cache-dir \
    click \
    pyyaml \
    jsonschema \
    jinja2 \
    defusedxml \
    rich \
    pydantic \
    matplotlib \
    "numpy<2"

# --- ROS workspace setup ---
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc && \
    echo "export GAZEBO_MODEL_PATH=/opt/ros/humble/share/turtlebot3_gazebo/models:\${GAZEBO_MODEL_PATH}" >> /root/.bashrc

WORKDIR /workspace

# --- Entrypoint ---
COPY docker/docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh
ENTRYPOINT ["/docker-entrypoint.sh"]
CMD ["bash"]
