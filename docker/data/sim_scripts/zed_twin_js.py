#!/usr/bin/env python3
"""Publica /ufactory/joint_states leyendo el Lite 6 con el SDK, para el gemelo digital cuando el robot se
maneja con el SDK (zed_pick_test.py, zed_torre.py) y no con el driver de ROS. Solo lee: no envía comandos.
    python3 zed_twin_js.py
"""
import time

import rclpy
from sensor_msgs.msg import JointState
from xarm.wrapper import XArmAPI

rclpy.init()
n = rclpy.create_node('zed_twin_js')
pub = n.create_publisher(JointState, '/ufactory/joint_states', 10)
arm = XArmAPI('192.168.1.153', is_radian=True)
time.sleep(1.5)
names = [f'joint{i}' for i in range(1, 7)]
while rclpy.ok():
    m = JointState(name=names, position=[float(v) for v in arm.angles[:6]])
    m.header.stamp = n.get_clock().now().to_msg()
    pub.publish(m)
    time.sleep(0.05)
