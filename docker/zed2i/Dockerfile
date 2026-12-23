# Driver de la ZED 2i (ZED SDK 5.6.1 + zed-ros2-wrapper) para ROS 2 Jazzy, aparte de la imagen del robot.
# Build (desde la raíz del repo): docker build -t lite6_zed2i:jazzy -f docker/zed2i/Dockerfile docker
# Requiere la imagen lite6_zed:jazzy, de donde se toma el repositorio apt de ROS con su clave.
FROM stereolabs/zed:5.6.1-devel-cuda13.0-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive ROS_DISTRO=jazzy LANG=C.UTF-8 LC_ALL=C.UTF-8

COPY --from=lite6_zed:jazzy /usr/share/ros-apt-source/ros2.sources /etc/apt/sources.list.d/ros2.sources
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git usbutils libopencv-dev nlohmann-json3-dev \
        python3-colcon-common-extensions ros-jazzy-ros-base ros-jazzy-launch-xml \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /zed_ws
RUN git clone -q --depth 1 --branch v5.6.1 https://github.com/stereolabs/zed-ros2-wrapper.git src/zed-ros2-wrapper \
    && touch src/zed-ros2-wrapper/zed_debug/COLCON_IGNORE

# Sin rosdep: raw.githubusercontent.com está bloqueado en la red del laboratorio.
COPY install_deps.py /usr/local/bin/install_deps.py
RUN sed -i "s/^MANUAL = {/MANUAL = {\n    'nlohmann-json-dev': 'nlohmann-json3-dev',/" /usr/local/bin/install_deps.py \
    && apt-get update && python3 /usr/local/bin/install_deps.py src \
    && rm -rf /var/lib/apt/lists/*

RUN . /opt/ros/jazzy/setup.sh \
    && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release \
    && echo 'source /opt/ros/jazzy/setup.bash && source /zed_ws/install/setup.bash' >> /root/.bashrc

CMD ["sleep", "infinity"]
