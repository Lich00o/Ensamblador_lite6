"""Genesis World: Lite 6 + cámara RGB-D simulada (X verdadero conocido) + ventosa + piezas.

Alternativa a sim_gazebo.launch.py con los mismos tópicos, servicios y acciones (contenedor sim-genesis,
GPU NVIDIA). Lee los mismos mundos .sdf.

  ros2 launch lite6_handeye sim_genesis.launch.py                 # visor de Genesis + RViz
  ros2 launch lite6_handeye sim_genesis.launch.py gui:=false rviz:=false
  ros2 launch lite6_handeye sim_genesis.launch.py pieces:=cube_1,cube_2,cube_3 \
      piece_colors:=cube_2:azul piece_poses:='cube_3:0.14,-0.22,0.5'

Después, igual que con Gazebo:
  ros2 launch lite6_handeye auto_calibrate.launch.py camera:=sim
  ros2 service call /handeye_auto_calibrator/start std_srvs/srv/Trigger
  ros2 run lite6_handeye compare_gt

El robot arranca ya en la pose "ready". X verdadero = prior del CAD perturbado por cam_error; se escribe en
ground_truth_file.
"""

import os

import yaml
from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from lite6_handeye import calib_io, genesis_scene, sim_camera, sim_vacuum
from lite6_handeye.launch_utils import node_params
from lite6_handeye.presets import CAMERAS
from lite6_handeye.transforms import inv_T


def _setup(context):
    g = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    from uf_ros_lib.moveit_configs_builder import MoveItConfigsBuilder

    share = get_package_share_directory('lite6_handeye')
    meshes = os.path.join(share, 'sim', 'meshes')
    params_file = g('params_file')
    cam = CAMERAS['sim']

    # --- X verdadero y ground truth (mismo cálculo que sim_gazebo)
    zed = g('camera_model') == 'zed2i'
    prior = (list(sim_camera.ZED_X_PRIOR) if zed else node_params(params_file, 'handeye_auto_calibrator').get(
        'x_prior_xyz_rpy', [0.0, -0.06, 0.04, 0.0, 0.0, 0.0]))
    X_true, T_eef_link = sim_camera.true_transforms(prior, [float(v) for v in g('cam_error').split()])
    if g('camera_x').strip():
        X_true = calib_io.tf_dict_to_T(calib_io.load_result(g('camera_x'))['eef_to_optical'])
        T_eef_link = X_true @ inv_T(sim_camera.T_LINK_OPTICAL)
    calib_io.save_ground_truth(g('ground_truth_file'), X_true, T_eef_link, {
        'robot_effector_frame': 'link_eef', 'camera_root_frame': cam['camera_root_frame'],
        'optical_frame': cam['optical_frame']})

    # --- robot_description (xarm) + soporte + cámara + ventosa
    world_name = os.path.splitext(g('world'))[0]
    vacuum = g('vacuum') == 'true' or (g('vacuum') == 'auto' and world_name.startswith('pick_place'))
    pieces = [p for p in g('pieces').split(',') if p] if vacuum else []
    moveit_config = MoveItConfigsBuilder(
        context=context, controllers_name='fake_controllers', dof='6', robot_type='lite', prefix='',
        hw_ns='ufactory', limited='true', attach_to='world', attach_xyz='"0 0 0"', attach_rpy='"0 0 0"',
        add_other_geometry='true', geometry_type='mesh', geometry_mass='0.12',
        geometry_mesh_filename='file://' + os.path.join(
            meshes, 'soporte_zed2i.stl' if zed else 'soporte_camara.stl'),
    ).to_moveit_configs()
    desc = genesis_scene.decorate_description(
        moveit_config.robot_description['robot_description'], T_eef_link, meshes, zed=zed,
        optical_frame=cam['optical_frame'],
        vacuum_mesh=os.path.join(get_package_share_directory('xarm_description'), 'meshes', 'vacuum_gripper',
                                 'lite', 'visual', 'vacuum_gripper_lite.dae') if vacuum else None)
    moveit_config.robot_description['robot_description'] = desc
    srdf = moveit_config.robot_description_semantic['robot_description_semantic']
    moveit_config.robot_description_semantic['robot_description_semantic'] = sim_camera.inject(
        srdf, sim_camera.srdf_disable(['link6', 'other_geometry_link'])
        + (sim_vacuum.srdf_snippet() if vacuum else ''))

    sim = Node(package='lite6_handeye', executable='genesis_sim_node', name='genesis_sim', output='screen',
               # al cerrar el visor (o si falla) termina todo, como con la GUI de Gazebo
               on_exit=[EmitEvent(event=Shutdown(reason='terminó genesis_sim'))],
               parameters=[{
                   'robot_description': ParameterValue(desc, value_type=str),
                   'world_file': os.path.join(share, 'sim', 'worlds', g('world')),
                   'pieces': pieces or [''],
                   'piece_colors': ParameterValue(g('piece_colors'), value_type=str),
                   'piece_poses': ParameterValue(g('piece_poses'), value_type=str),
                   'vacuum': vacuum,
                   'gui': g('gui').lower() == 'true',
                   'backend': g('backend'),
                   'real_time_factor': float(g('real_time_factor')),
                   'ready': [float(v) for v in g('ready').split()]
                   or (genesis_scene.READY_ZED if zed else genesis_scene.READY),
                   'camera_model': g('camera_model'),
                   'ground_truth_file': g('ground_truth_file'),
                   'camera_rate': float(g('camera_rate')),
                   'depth_rate': float(g('depth_rate')),
                   'image_noise': float(g('image_noise')),
                   'lamp': ParameterValue(g('lamp'), value_type=str),
                   'lamp_level': float(g('lamp_level')),
                   'cloud_min_range': float(g('cloud_min_range') or (0.3 if zed else cam['cloud_min_range'])),
               }])
    rsp = Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
               parameters=[{'use_sim_time': True, 'robot_description': ParameterValue(desc, value_type=str)}])
    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('xarm_moveit_config'), 'launch', '_robot_moveit_common2.launch.py')),
        launch_arguments={'prefix': '', 'attach_to': 'world', 'attach_xyz': '"0 0 0"',
                          'attach_rpy': '"0 0 0"', 'no_gui_ctrl': 'false', 'show_rviz': g('rviz'),
                          'use_sim_time': 'true',
                          'moveit_config_dump': yaml.dump(moveit_config.to_dict())}.items())
    # Raíz de la cámara -> óptico (como lo haría un driver real); sin padre hasta calibrar.
    rpy = sim_camera.LINK_TO_OPTICAL_RPY
    cam_tf = Node(package='tf2_ros', executable='static_transform_publisher', name='sim_camera_tf',
                  arguments=['--x', '0', '--y', '0', '--z', '0',
                             '--roll', str(rpy[0]), '--pitch', str(rpy[1]), '--yaw', str(rpy[2]),
                             '--frame-id', cam['camera_root_frame'], '--child-frame-id', cam['optical_frame']],
                  parameters=[{'use_sim_time': True}])
    detector = Node(package='lite6_handeye', executable='charuco_detector', name='charuco_detector',
                    output='screen',
                    parameters=[node_params(params_file, 'charuco_detector', {
                        'image_topic': cam['image_topic'], 'camera_info_topic': cam['camera_info_topic'],
                        'use_sim_time': True})])
    return [sim, rsp, moveit, cam_tf, detector]


def generate_launch_description():
    share = get_package_share_directory('lite6_handeye')
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', description='Visor 3D de Genesis'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('world', default_value='handeye_table.sdf'),
        DeclareLaunchArgument('vacuum', default_value='auto',
                              description='Ventosa simulada: true | false | auto (solo mundos pick_place*)'),
        DeclareLaunchArgument('pieces', default_value='cube_1',
                              description='Piezas que la ventosa puede agarrar. Las que no están en el mundo se '
                                          'agregan: cube_2 y cube_3 tienen pose y color por defecto'),
        DeclareLaunchArgument('piece_colors', default_value='', description='p. ej. cube_1:rojo,cube_2:azul'),
        DeclareLaunchArgument('piece_poses', default_value='',
                              description='p. ej. "cube_2:0.15,0.22,0.1;cube_3:0.14,-0.22" (x, y[, yaw]; m, rad)'),
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(share, 'config', 'lite6_handeye.yaml')),
        # Error de montaje respecto del CAD (x y z [m] roll pitch yaw [rad]) -> X verdadero
        DeclareLaunchArgument('cam_error', default_value='0.008 -0.005 0.006 0.035 -0.052 0.070'),
        DeclareLaunchArgument('ground_truth_file',
                              default_value=os.path.expanduser('~/.ros/lite6_handeye/sim_ground_truth.yaml')),
        DeclareLaunchArgument('camera_model', default_value='astra_pro_plus',
                              description='astra_pro_plus | zed2i | generic'),
        DeclareLaunchArgument('camera_x', default_value='',
                              description='Calibración (eef_to_optical) que define dónde va la cámara'),
        DeclareLaunchArgument('ready', default_value='',
                              description='Pose articular inicial (rad, separada por espacios); vacío = READY (READY_ZED con zed2i)'),
        DeclareLaunchArgument('camera_rate', default_value='15.0', description='Hz de la cámara RGB'),
        DeclareLaunchArgument('depth_rate', default_value='5.0', description='Hz de la nube de puntos'),
        DeclareLaunchArgument('image_noise', default_value='0.005', description='Ruido de imagen (0-1)'),
        DeclareLaunchArgument('lamp', default_value='5 0 3',
                              description='Lámpara lateral que proyecta sombras: "x y z" (m), o no'),
        DeclareLaunchArgument('lamp_level', default_value='1.0', description='Luz de la lámpara en la mesa'),
        DeclareLaunchArgument('cloud_min_range', default_value='',
                              description='Rango mínimo de la nube (m); vacío = el del sensor'),
        DeclareLaunchArgument('backend', default_value='gpu', description='gpu | cpu'),
        DeclareLaunchArgument('real_time_factor', default_value='1.0',
                              description='Velocidad respecto del tiempo real; 0 = sin límite'),
        OpaqueFunction(function=_setup),
    ])
