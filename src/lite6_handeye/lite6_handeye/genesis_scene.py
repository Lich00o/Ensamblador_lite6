"""Escena de Genesis World equivalente a los mundos de Gazebo (sin ROS): Lite 6 + mesa + tablero + piezas.

- `robot_description`: URDF del Lite 6 (xarm_description) con soporte, cámara y ventosa, igual que en
  sim_gazebo.launch.py.
- `load_world`: lee el mismo .sdf que usa Gazebo (sim/worlds/*.sdf), para no duplicar la geometría.
- `GenesisSim`: escena de Genesis con control articular, ventosa (weld) y cámaras.

Prueba sin ROS (dentro del contenedor de Genesis): robot en READY y piezas quietas sobre la mesa
  python3 -m lite6_handeye.genesis_scene --headless
  python3 -m lite6_handeye.genesis_scene                # con visor 3D
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

from . import sim_camera, sim_vacuum
from .transforms import T_from_xyz_rpy, make_T

JOINTS = [f'joint{i}' for i in range(1, 7)]
READY = [0.0, 0.2, 1.0, 0.0, 0.8, 0.0]
# Con la ZED 2i, READY mete la cámara en link4 (-16 mm): J6 girado ~85° la aleja (13 mm de holgura)
READY_ZED = [0.1811, -0.0996, 0.9403, 0.0, 1.0398, 1.4901]
LAMP_TARGET = (0.25, 0.0, 0.0)            # a dónde apunta la lámpara lateral
PIECE_SIZE = 0.030
PIECE_MASS = 0.025
PIECE_MU = 0.6

# Control de posición. El robot no siente la gravedad (compensada, como en Gazebo), así que kp solo fija
# cuánto cede al tocar algo y kv queda cerca del amortiguamiento crítico (inercia + ARMATURE de cada eje).
KP = np.array([4000.0, 4000.0, 2500.0, 500.0, 800.0, 400.0])
KV = np.array([100.0, 100.0, 60.0, 12.0, 14.0, 7.0])
# Inercia de rotor. La muñeca casi no tiene reducción (1 - 2.4) ni par (1.4 - 3.3 N·m): con 0.1, el valor por
# defecto de Genesis, J6 se pasa más de 1° al frenar
ARMATURE = np.array([0.1, 0.1, 0.1, 0.02, 0.02, 0.02])
# Tope físico de J1, J4 y J6 en el Lite 6 (±360°). El URDF lleva limited:=true (±178°), que es solo para que
# MoveIt planifique sin vueltas completas: assembly_executor usa J6 hasta 200° (pick_place.UNWIND_LIMITS)
FULL_TURN_JOINTS = (0, 3, 5)

# Piezas que se piden y no están en el .sdf: (color RGB, x, y, yaw), sobre la mesa y fuera de la zona de armado
EXTRA_PIECES = {
    'cube_1': ((0.15, 0.65, 0.20), 0.270, 0.2375, 0.30),
    'cube_2': ((0.80, 0.10, 0.10), 0.150, 0.220, -0.20),
    'cube_3': ((0.90, 0.75, 0.08), 0.140, -0.220, 0.50),
}
# Mismos nombres que cube_survey.HUE_CENTERS
COLORS = {'rojo': (0.80, 0.10, 0.10), 'naranja': (0.90, 0.42, 0.08), 'amarillo': (0.90, 0.75, 0.08),
          'verde': (0.15, 0.65, 0.20), 'celeste': (0.10, 0.55, 0.80), 'azul': (0.10, 0.16, 0.75),
          'morado': (0.45, 0.12, 0.70), 'rosa': (0.85, 0.15, 0.50),
          'blanco': (0.95, 0.95, 0.95), 'gris': (0.35, 0.35, 0.35), 'negro': (0.05, 0.05, 0.05)}


# ---------------------------------------------------------------- robot
def decorate_description(desc, T_eef_link, meshes_dir, *, zed=False, vacuum_mesh=None, camera_spec=None,
                         optical_frame='sim_camera_optical_frame'):
    """Agrega al URDF de xarm_description la cámara, su frame verdadero (sim_camera_gt) y la ventosa."""
    # Rozamiento realista, como en sim_gazebo: con el de xarm_description (1.0), a J4/J6 casi no les queda par
    # (máx. 1.364 N·m) y no llegan al destino
    desc = desc.replace('<dynamics damping="1.0" friction="1.0"/>', '<dynamics damping="0.1" friction="0.0"/>')
    body = (sim_camera.zed_body_snippet() if zed else
            sim_camera.body_snippet('file://' + os.path.join(meshes_dir, 'orbbec_astra_pro_plus.stl')))
    desc = sim_camera.inject(desc, body + sim_camera.urdf_snippet(
        T_eef_link, topic='sim_camera', optical_frame=optical_frame, **(camera_spec or {})))
    if vacuum_mesh:
        desc = sim_camera.inject(desc, sim_vacuum.urdf_snippet('file://' + vacuum_mesh, []))
    return desc


def robot_description(T_eef_link, *, zed=False, vacuum=True):
    """URDF completo sin launch ni MoveIt (para la prueba standalone)."""
    import xacro
    from ament_index_python import get_package_share_directory
    meshes = os.path.join(get_package_share_directory('lite6_handeye'), 'sim', 'meshes')
    xarm = get_package_share_directory('xarm_description')
    desc = xacro.process_file(os.path.join(xarm, 'urdf', 'xarm_device.urdf.xacro'), mappings={
        'dof': '6', 'robot_type': 'lite', 'hw_ns': 'ufactory', 'limited': 'true',
        'add_other_geometry': 'true', 'geometry_type': 'mesh', 'geometry_mass': '0.12',
        'geometry_mesh_filename': 'file://' + os.path.join(
            meshes, 'soporte_zed2i.stl' if zed else 'soporte_camara.stl')}).toxml()
    return decorate_description(desc, T_eef_link, meshes, zed=zed, vacuum_mesh=os.path.join(
        xarm, 'meshes', 'vacuum_gripper', 'lite', 'visual', 'vacuum_gripper_lite.dae') if vacuum else None)


def urdf_for_genesis(desc, share_dir=None):
    """URDF con lo que entiende Genesis: sin <gazebo>/<ros2_control>/<transmission> y con rutas de malla
    absolutas. share_dir(paquete) resuelve package:// (por defecto, ament)."""
    if share_dir is None:
        from ament_index_python import get_package_share_directory as share_dir
    root = ET.fromstring(desc)
    for tag in ('gazebo', 'ros2_control', 'transmission'):
        for e in root.findall(tag):
            root.remove(e)
    for m in root.iter('mesh'):
        f = m.get('filename')
        if f.startswith('package://'):
            pkg, rel = f[len('package://'):].split('/', 1)
            f = os.path.join(share_dir(pkg), rel)
        m.set('filename', f[len('file://'):] if f.startswith('file://') else f)
    return ET.tostring(root, encoding='unicode')


# ---------------------------------------------------------------- mundo (.sdf)
@dataclass
class Shape:
    kind: str                       # 'box' | 'plane' | 'board'
    T: np.ndarray
    size: tuple
    color: tuple = (0.5, 0.5, 0.5)
    collision: bool = False
    visual: bool = True
    mu: float = 1.0
    texture: str = ''


@dataclass
class Piece:
    name: str
    T: np.ndarray
    size: tuple = (PIECE_SIZE,) * 3
    color: tuple = (0.5, 0.5, 0.5)
    mass: float = PIECE_MASS
    mu: float = PIECE_MU


@dataclass
class World:
    ambient: tuple = (0.5, 0.5, 0.5)
    background: tuple = (0.7, 0.7, 0.7)
    light_dir: tuple = (0.0, 0.0, -1.0)
    light_diffuse: tuple = (0.8, 0.8, 0.8)
    shapes: list = field(default_factory=list)
    pieces: dict = field(default_factory=dict)
    skipped: list = field(default_factory=list)


def _floats(e, default):
    return tuple(float(v) for v in e.text.split()) if e is not None and e.text else tuple(default)


def _pose(e):
    v = _floats(e.find('pose') if e is not None else None, (0,) * 6)
    return T_from_xyz_rpy(v[:3], v[3:])


def _geometry(e):
    """('box' | 'plane', tamaño) de un <visual>/<collision>, o None si la forma no está soportada."""
    g = e.find('geometry')
    for kind in ('box', 'plane'):
        if g.find(kind) is not None:
            return kind, _floats(g.find(f'{kind}/size'), (1, 1, 1))
    return None


# Marcos de cinta del .sdf: no se simulan. Las zonas se designan desde la app (assembly_origin_xy), no con marcas
ZONE_MARKS = ('zone_pick', 'zone_assembly')


def load_world(path, omit=ZONE_MARKS):
    """Lee un mundo SDF del proyecto: cajas y planos estáticos, cubos dinámicos (piezas) y el ChArUco.
    Lo que no se reconoce (p. ej. person_target) queda en `skipped`. `omit`: modelos que no se cargan."""
    w = ET.parse(path).getroot().find('world')
    out = World()
    scene, light = w.find('scene'), w.find('light')
    if scene is not None:
        out.ambient = _floats(scene.find('ambient'), (0.5,) * 4)[:3]
        out.background = _floats(scene.find('background'), (0.7,) * 4)[:3]
    if light is not None:
        out.light_dir = _floats(light.find('direction'), (0, 0, -1))
        out.light_diffuse = _floats(light.find('diffuse'), (0.8,) * 4)[:3]
    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), 'models')
    for inc in w.findall('include'):
        name = inc.findtext('uri', '').replace('model://', '')
        if name != 'charuco_board':
            out.skipped.append(name)
            continue
        d = os.path.join(models_dir, name)
        m = ET.parse(os.path.join(d, 'model.sdf')).getroot()
        tex = next(m.iter('albedo_map')).text.replace('model://charuco_board', d)
        out.shapes.append(Shape('board', _pose(inc), _floats(next(m.iter('plane')).find('size'), (0.17, 0.23)),
                                (1.0, 1.0, 1.0), texture=tex))
    for m in w.findall('model'):
        if m.get('name') in omit:
            continue
        static = (m.findtext('static') or 'false').strip() == 'true'
        for link in m.findall('link'):
            T_link = _pose(m) @ _pose(link)
            cols = [(_geometry(c), T_link @ _pose(c), float(c.findtext('surface/friction/ode/mu', '1.0')))
                    for c in link.findall('collision')]
            vis = [(_geometry(v), T_link @ _pose(v), _floats(v.find('material/diffuse'), (0.5,) * 4)[:3])
                   for v in link.findall('visual')]
            if any(g is None for g, *_ in cols + vis):
                out.skipped.append(m.get('name'))
                continue
            if not static:
                (g, T, mu), color = cols[0], vis[0][2]
                out.pieces[m.get('name')] = Piece(
                    m.get('name'), T, g[1], color, float(link.findtext('inertial/mass', str(PIECE_MASS))), mu)
                continue
            # colisión y visual iguales -> una sola entidad
            for g, T, color in vis:
                same = next((c for c in cols if c[0] == g and np.allclose(c[1], T)), None)
                if same is not None:
                    cols.remove(same)
                out.shapes.append(Shape(g[0], T, g[1], color, same is not None, True, same[2] if same else 1.0))
            out.shapes += [Shape(g[0], T, g[1], collision=True, visual=False, mu=mu) for g, T, mu in cols]
    return out


def parse_piece_poses(text):
    """'cube_2:0.15,0.22,0.1; cube_3:0.14,-0.22' -> {'cube_2': (0.15, 0.22, 0.1), 'cube_3': (0.14, -0.22, 0.0)}"""
    out = {}
    for item in filter(None, (s.strip() for s in (text or '').split(';'))):
        name, sep, vals = item.partition(':')
        v = [float(x) for x in vals.split(',')] if sep else []
        if len(v) not in (2, 3):
            raise ValueError(f'piece_poses: {item!r} (formato pieza:x,y[,yaw])')
        out[name.strip()] = (v[0], v[1], v[2] if len(v) == 3 else 0.0)
    return out


def select_pieces(world, names, colors=None, poses=None):
    """Piezas a simular: las del .sdf que estén en `names`, más las que falten (EXTRA_PIECES o `poses`).
    colors: {nombre: color de COLORS}; poses: {nombre: (x, y, yaw)}. Ambos mandan sobre el .sdf."""
    colors, poses = colors or {}, poses or {}
    unknown = (set(colors) | set(poses)) - set(names)
    if unknown:
        raise ValueError(f'color o pose para piezas que no están en pieces: {", ".join(sorted(unknown))}')
    out = {}
    for n in names:
        if n in world.pieces:
            p = world.pieces[n]
            p = Piece(n, p.T, p.size, p.color, p.mass, p.mu)
        else:
            if n not in EXTRA_PIECES and n not in poses:
                raise ValueError(f'la pieza {n!r} no está en el mundo: indicar su pose en piece_poses')
            c, x, y, yaw = EXTRA_PIECES.get(n, ((0.5, 0.5, 0.5), 0.0, 0.0, 0.0))
            p = Piece(n, T_from_xyz_rpy([x, y, PIECE_SIZE / 2], [0, 0, yaw]), color=c)
        if n in poses:
            x, y, yaw = poses[n]
            p.T = T_from_xyz_rpy([x, y, p.size[2] / 2], [0, 0, yaw])
        if n in colors:
            p.color = COLORS[colors[n]]
        out[n] = p
    return out


# ---------------------------------------------------------------- cámara
def camera_K(width, height, hfov):
    """K (OpenCV: centro del primer píxel en 0) del pinhole de Genesis: píxeles cuadrados y centro óptico en
    el centro de la imagen, que en esa convención cae en (W - 1) / 2."""
    f = width / (2.0 * np.tan(hfov / 2.0))
    return np.array([[f, 0.0, (width - 1) / 2.0], [0.0, f, (height - 1) / 2.0], [0.0, 0.0, 1.0]])


def vertical_fov_deg(width, height, hfov):
    """Genesis define el pinhole por el FOV vertical; el proyecto, por el horizontal."""
    return float(np.degrees(2.0 * np.arctan(np.tan(hfov / 2.0) * height / width)))


# óptico (x derecha, y abajo, z adelante) -> cámara OpenGL de Genesis (x derecha, y arriba, z atrás)
T_OPTICAL_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def depth_to_cloud(depth, K, z_min, z_max):
    """Profundidad (m, a lo largo del eje óptico) -> puntos (h, w, 3) en el marco del link de la cámara
    (x adelante, y izquierda, z arriba), como los publica gz. Fuera de [z_min, z_max]: inf."""
    h, w = depth.shape
    z = np.where((depth >= z_min) & (depth <= z_max), depth, np.inf).astype(np.float32)
    u = ((np.arange(w) - K[0, 2]) / K[0, 0]).astype(np.float32)
    v = ((np.arange(h) - K[1, 2]) / K[1, 1]).astype(np.float32)[:, None]
    ok = np.isfinite(z)
    d = np.where(ok, z, 0.0)
    out = np.stack([z, np.where(ok, -u * d, np.inf), np.where(ok, -v * d, np.inf)], axis=-1)
    return out.astype(np.float32)


# ---------------------------------------------------------------- Genesis
def _np(t):
    return t.detach().cpu().numpy().astype(float) if hasattr(t, 'detach') else np.asarray(t, float)


def _wxyz(T):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
    return (float(w), float(x), float(y), float(z))


def _board_obj(shape, directory):
    """Plano texturizado: +x del modelo = derecha del dibujo, +y = parte superior (como en model.sdf)."""
    w, h = shape.size[0] / 2, shape.size[1] / 2
    path = os.path.join(directory, 'charuco_board.obj')
    with open(path, 'w') as f:
        for x, y, u, v in ((-w, -h, 0, 0), (w, -h, 1, 0), (w, h, 1, 1), (-w, h, 0, 1)):
            f.write(f'v {x} {y} 0\nvt {u} {v}\n')
        f.write('vn 0 0 1\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n')
    return path


def _flat_faces(args):
    """Separa los vértices de cada triángulo. gs-madrona promedia las normales en los vértices compartidos: un
    cubo sale con un brillo redondeado, corrido hacia la luz, y una red aprende a apuntar a ese brillo."""
    v0, f0, t0 = args['mesh_vertex_offsets'], args['mesh_face_offsets'], args['mesh_texcoord_offsets']
    V, Fc, uv = args['mesh_vertices'], args['mesh_faces'], args['mesh_texcoords']
    ends = np.append(f0[1:], len(Fc))
    verts, faces, uvs, vo, to, nv, nt = [], [], [], [], [], 0, 0
    for i in range(len(v0)):
        f = Fc[f0[i]:ends[i]].reshape(-1)
        verts.append(V[v0[i] + f])
        faces.append(np.arange(len(f), dtype=np.int32).reshape(-1, 3))
        vo.append(nv)
        nv += len(f)
        if t0[i] >= 0:
            uvs.append(uv[t0[i] + f])
            to.append(nt)
            nt += len(f)
        else:
            to.append(-1)
    args.update(mesh_vertices=np.concatenate(verts), mesh_faces=np.concatenate(faces),
                mesh_vertex_offsets=np.array(vo, np.int32), mesh_texcoord_offsets=np.array(to, np.int32),
                mesh_texcoords=np.concatenate(uvs) if uvs else uv)
    return args


class GenesisSim:
    """Simulación completa. Todos los métodos se llaman desde el hilo que la creó (contexto OpenGL)."""

    def __init__(self, urdf, world, pieces, *, q0=None, dt=0.01, substeps=5, backend='gpu', viewer=False,
                 cameras=None, n_envs=0, batch_render=False, env_spacing=0.0,
                 lamp=None, lamp_level=1.0):
        """urdf: texto ya pasado por urdf_for_genesis. cameras: {nombre: (width, height, hfov)}.

        n_envs > 0: copias en paralelo, para entrenar; el estado lleva entonces una dimensión más y los métodos
        de lectura, ventosa y render de esta clase no sirven (usar robot, pieces y cameras directamente).
        batch_render: cámaras con gs-madrona (todas las copias a la vez, en GPU).
        env_spacing: separación (m) entre copias en el visor; no cambia las poses.
        lamp: (x, y, z) m de una lámpara lateral que apunta a la mesa; proyecta sombras en tiempo real (las del
        robot se mueven con él). lamp_level: cuánta luz da en la mesa, respecto de la luz de arriba. No va con
        batch_render."""
        import genesis as gs
        self.gs = gs
        if not getattr(gs, '_initialized', False):
            gs.init(backend={'gpu': gs.gpu, 'cuda': gs.cuda, 'cpu': gs.cpu}[backend], logging_level='warning')
        self.dt = float(dt)
        self.steps = 0
        self.held = None
        self._tmp = tempfile.TemporaryDirectory(prefix='lite6_genesis_')
        light = gs.options.vis.DirectionalLight(dir=world.light_dir, color=world.light_diffuse, intensity=2.0)
        lights = [light]
        if lamp is not None:
            # foco y no bombilla: concentra el mapa de sombras en la mesa. Su brillo cae con el cuadrado de la distancia
            to = np.array(LAMP_TARGET) - np.asarray(lamp, float)
            dist = float(np.linalg.norm(to))
            lights.append(gs.options.vis.SpotLight(pos=tuple(map(float, lamp)), dir=tuple(to / dist), color=(1.0, 1.0, 1.0),
                                                   intensity=2.0 * float(lamp_level) * dist ** 2, cutoff=20.0))
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=int(substeps), gravity=(0.0, 0.0, -9.81)),
            # sin autocolisión del robot, como en Gazebo (self_collide = false): eso lo revisa MoveIt
            rigid_options=gs.options.RigidOptions(enable_self_collision=False, max_dynamic_constraints=4),
            vis_options=gs.options.VisOptions(ambient_light=world.ambient, background_color=world.background,
                                              shadow=lamp is not None, lights=lights, split_envs=n_envs > 0),
            viewer_options=gs.options.ViewerOptions(camera_pos=(1.1, -0.7, 0.8), camera_lookat=(0.2, 0.0, 0.1),
                                                    camera_fov=40),
            renderer=gs.renderers.BatchRenderer(use_rasterizer=True) if batch_render else gs.renderers.Rasterizer(),
            show_viewer=bool(viewer))
        self.n_envs = int(n_envs)
        self.batch_render = bool(batch_render)
        if batch_render:                         # gs-madrona no usa las luces de VisOptions
            # luz pareja desde los 6 lados: la dirección de la luz la pone quien entrena, distinta en cada copia
            for d in np.vstack([np.eye(3), -np.eye(3)]):
                self.scene.add_light(pos=(0.0, 0.0, 2.0), dir=tuple(d), color=(1.0, 1.0, 1.0),
                                     intensity=0.7, directional=True, castshadow=False)
        for s in world.shapes:
            self._add_shape(s)
        self.pieces = {n: self.scene.add_entity(
            gs.morphs.Box(size=p.size, pos=tuple(p.T[:3, 3]), quat=_wxyz(p.T)),
            material=gs.materials.Rigid(rho=p.mass / float(np.prod(p.size)), friction=p.mu),
            surface=gs.surfaces.Rough(color=p.color)) for n, p in pieces.items()}
        self.piece_size = {n: p.size for n, p in pieces.items()}
        path = os.path.join(self._tmp.name, 'lite6.urdf')
        with open(path, 'w') as f:
            f.write(urdf)
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(file=path, fixed=True, links_to_keep=['link_eef'],
                           prioritize_urdf_material=True),
            material=gs.materials.Rigid(gravity_compensation=1.0))
        near = 0.01 if n_envs else 0.05          # al entrenar la cámara baja a pocos cm: que no recorte los cubos
        self.cameras = {n: self.scene.add_camera(res=(w, h), fov=vertical_fov_deg(w, h, hfov), near=near, far=5.0)
                        for n, (w, h, hfov) in (cameras or {}).items()}
        if batch_render:
            meshes = self.scene.visualizer.batch_renderer._geom_retriever
            original = meshes.retrieve_rigid_meshes_static
            meshes.retrieve_rigid_meshes_static = lambda: _flat_faces(original())
        self.scene.build(n_envs=self.n_envs, env_spacing=(env_spacing, env_spacing))

        self.dofs = [self.robot.get_joint(j).dofs_idx_local[0] for j in JOINTS]
        self.eef = self.robot.get_link('link_eef')
        effort = {j.get('name'): float(j.find('limit').get('effort'))
                  for j in ET.fromstring(urdf).findall('joint') if j.get('name') in JOINTS}
        lim = np.array([effort[j] for j in JOINTS])
        self.robot.set_dofs_armature(ARMATURE, self.dofs)
        self.robot.set_dofs_kp(KP, self.dofs)
        self.robot.set_dofs_kv(KV, self.dofs)
        self.robot.set_dofs_force_range(-lim, lim, self.dofs)
        turn = [self.dofs[i] for i in FULL_TURN_JOINTS]
        self.robot.set_dofs_limit(np.full(3, -2 * np.pi), np.full(3, 2 * np.pi), turn)
        q0 = np.asarray(READY if q0 is None else q0, float)
        self.robot.set_dofs_position(np.tile(q0, (self.n_envs, 1)) if self.n_envs else q0, self.dofs)
        self.command(q0)

    def _add_shape(self, s):
        gs = self.gs
        pos, quat = tuple(s.T[:3, 3]), _wxyz(s.T)
        surface = gs.surfaces.Rough(color=s.color)
        kw = dict(collision=s.collision, visualization=s.visual, fixed=True)
        if s.kind == 'plane':
            morph = gs.morphs.Plane(pos=pos, normal=tuple(s.T[:3, 2]), plane_size=s.size[:2], **kw)
        elif s.kind == 'board':
            morph = gs.morphs.Mesh(file=_board_obj(s, self._tmp.name), pos=pos, quat=quat, **kw)
            texture = s.texture
            if self.batch_render:                # gs-madrona solo acepta texturas RGBA
                from PIL import Image
                texture = os.path.join(self._tmp.name, 'charuco_rgba.png')
                Image.open(s.texture).convert('RGBA').save(texture)
            surface = gs.surfaces.Rough(diffuse_texture=gs.textures.ImageTexture(image_path=texture))
        else:
            morph = gs.morphs.Box(size=s.size, pos=pos, quat=quat, **kw)
        self.scene.add_entity(morph, material=gs.materials.Rigid(friction=min(max(s.mu, 0.01), 5.0)), surface=surface)

    # -------------------------------------------------------- robot
    @property
    def time(self):
        return self.steps * self.dt

    def command(self, q, qd=None):
        q = np.asarray(q, float)
        qd = np.zeros(6) if qd is None else np.asarray(qd, float)
        if self.n_envs:
            q, qd = (np.broadcast_to(v, (self.n_envs, 6)).copy() for v in (q, qd))
        self.robot.control_dofs_position_velocity(q, qd, self.dofs)

    def step(self):
        self.scene.step()
        self.steps += 1

    def joints(self):
        """(q, qd, esfuerzo) de joint1..joint6."""
        return (_np(self.robot.get_dofs_position(self.dofs)), _np(self.robot.get_dofs_velocity(self.dofs)),
                _np(self.robot.get_dofs_control_force(self.dofs)))

    @staticmethod
    def _T(entity):
        from scipy.spatial.transform import Rotation
        q = _np(entity.get_quat())
        return make_T(Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(), _np(entity.get_pos()))

    def T_eef(self):
        return self._T(self.eef)

    def tcp(self):
        return (self.T_eef() @ np.array([0.0, 0.0, sim_vacuum.TCP_OFFSET_M, 1.0]))[:3]

    # -------------------------------------------------------- piezas y ventosa
    def piece_T(self, name):
        return self._T(self.pieces[name])

    def suction_on(self, xy_tol=0.010, z_tol=0.006):
        """Pega la pieza cuya cara superior toca la punta (sim_vacuum.piece_in_contact). Nombre o None."""
        if self.held is None and self.pieces:
            poses = {n: tuple(self.piece_T(n)[:3, 3]) for n in self.pieces}
            size = float(next(iter(self.piece_size.values()))[2])
            name = sim_vacuum.piece_in_contact(self.tcp(), poses, size, xy_tol, z_tol)
            if name is not None:
                self.scene.rigid_solver.add_weld_constraint(self.eef.idx, self.pieces[name].base_link.idx)
                self.held = name
        return self.held

    def suction_off(self):
        """Suelta la pieza sostenida; devuelve su nombre o None."""
        name, self.held = self.held, None
        if name is not None:
            self.scene.rigid_solver.delete_weld_constraint(self.eef.idx, self.pieces[name].base_link.idx)
        return name

    # -------------------------------------------------------- cámaras
    def render(self, name, T_world_optical, rgb=True, depth=False):
        """(rgb uint8 | None, profundidad float m | None) desde un frame óptico ROS/OpenCV."""
        cam = self.cameras[name]
        cam.set_pose(transform=T_world_optical @ T_OPTICAL_GL)
        c, d, _, _ = cam.render(rgb=rgb, depth=depth)
        c = None if c is None else np.asarray(c.cpu() if hasattr(c, 'cpu') else c)[..., :3]
        d = None if d is None else np.asarray(d.cpu() if hasattr(d, 'cpu') else d, np.float32)
        return c, d


# ---------------------------------------------------------------- prueba standalone
def main(argv=None):
    ap = argparse.ArgumentParser(description='Escena de Genesis: robot en READY y piezas en reposo')
    ap.add_argument('--headless', action='store_true')
    ap.add_argument('--world', default='pick_place.sdf')
    ap.add_argument('--pieces', default='cube_1,cube_2,cube_3')
    ap.add_argument('--backend', default='gpu', choices=['gpu', 'cuda', 'cpu'])
    ap.add_argument('--seconds', type=float, default=5.0, help='tiempo simulado')
    ap.add_argument('--image', default='', help='guarda una vista de la escena y otra de la cámara de la muñeca')
    a = ap.parse_args(argv)
    from ament_index_python import get_package_share_directory
    from .person_tracker import lite6_fk
    share = get_package_share_directory('lite6_handeye')
    X, T_eef_link = sim_camera.true_transforms([0.0125, -0.070, 0.042, 0.0, 0.0, np.pi], [0.0] * 6)
    world = load_world(os.path.join(share, 'sim', 'worlds', a.world))
    pieces = select_pieces(world, [p for p in a.pieces.split(',') if p])
    A = sim_camera.ASTRA_PRO_PLUS
    sim = GenesisSim(urdf_for_genesis(robot_description(T_eef_link)), world, pieces, backend=a.backend,
                     viewer=not a.headless,
                     cameras={'wrist': (A['width'], A['height'], A['hfov']), 'scene': (1280, 720, np.deg2rad(60))})
    start = {n: sim.piece_T(n) for n in pieces}
    sim.step()                                   # compila los kernels
    n, t0 = int(a.seconds / sim.dt), time.perf_counter()
    for _ in range(n):
        sim.step()
    wall = time.perf_counter() - t0
    q, qd, _ = sim.joints()
    e_q = float(np.degrees(np.abs(q - READY)).max())
    e_fk = 1000 * float(np.linalg.norm(sim.T_eef()[:3, 3] - lite6_fk(q)[:3, 3]))
    print(f'{n * sim.dt:.1f} s simulados en {wall:.1f} s ({n * sim.dt / wall:.2f}x tiempo real)')
    print(f'READY: error máx. {e_q:.4f}°, velocidad máx. {np.abs(qd).max():.5f} rad/s; link_eef vs lite6_fk {e_fk:.3f} mm')
    ok = e_q < 0.5 and e_fk < 1.0
    for name in pieces:
        T, T0 = sim.piece_T(name), start[name]
        dz = 1000 * (T[2, 3] - sim.piece_size[name][2] / 2)
        dxy = 1000 * float(np.hypot(*(T[:2, 3] - T0[:2, 3])))
        tilt = float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))))
        print(f'{name}: base a {dz:+.3f} mm de la mesa, corrida {dxy:.3f} mm, inclinación {tilt:.3f}°')
        ok = ok and abs(dz) < 0.5 and dxy < 0.5 and tilt < 0.5
    if a.image:
        import cv2
        T = np.eye(4)
        z = np.array([0.15, 0.0, 0.1]) - np.array([1.0, -0.7, 0.8])
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        T[:3, :3], T[:3, 3] = np.c_[x, np.cross(z, x), z], (1.0, -0.7, 0.8)
        for view, pose in (('scene', T), ('wrist', sim.T_eef() @ X)):
            rgb, _ = sim.render(view, pose)
            cv2.imwrite(f'{os.path.splitext(a.image)[0]}_{view}.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    print('OK' if ok else 'FALLA')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
