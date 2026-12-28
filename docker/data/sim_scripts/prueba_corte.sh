#!/bin/bash
# Con robot falso (sin red): congela el controlador 0.4 s en movimiento y comprueba que el tope de atraso lo detiene.
export ROS_DOMAIN_ID=77; D=/home/ubuntu/.ros/lite6_handeye   # RViz abre siempre: tapar su binario si no hay pantalla
source /opt/ros/jazzy/setup.bash; source /ws/install/setup.bash
ros2 launch lite6_handeye bringup.launch.py fake:=true camera:=none rviz:=false > /tmp/b.log 2>&1 &
for _ in $(seq 40); do grep -q "activated lite6_traj_controller" /tmp/b.log && break; sleep 1; done
sleep 2; bash $D/sim_scripts/jtc_streaming.sh; ros2 param get --no-daemon --spin-time 5 /lite6_traj_controller constraints.joint1.trajectory
python3 - <<'P'
import rclpy,subprocess,time,threading
from rclpy.action import ActionClient
from control_msgs.action import FollowJointTrajectory as F
from trajectory_msgs.msg import JointTrajectoryPoint as Pt
rclpy.init(); n=rclpy.create_node('prueba'); c=ActionClient(n,F,'/lite6_traj_controller/follow_joint_trajectory'); c.wait_for_server(10)
def run(goal,stall):
    g=F.Goal(); g.trajectory.joint_names=[f'joint{i}' for i in range(1,7)]
    p=Pt(); p.positions=[goal,0.,0.5,0.,0.5,0.]; p.velocities=[0.]*6; p.time_from_start.sec=6; g.trajectory.points=[p]
    f=c.send_goal_async(g); rclpy.spin_until_future_complete(n,f); r=f.result().get_result_async()
    if stall:
        time.sleep(3); subprocess.run('pkill -STOP -f [r]os2_control_node; sleep 0.4; pkill -CONT -f [r]os2_control_node',shell=True)
    rclpy.spin_until_future_complete(n,r,timeout_sec=15); x=r.result().result
    print('con corte' if stall else 'sin corte','-> código',x.error_code,x.error_string,flush=True)
run(0.6,False); run(0.0,True)
P
