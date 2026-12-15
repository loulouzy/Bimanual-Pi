"""Construct a single X1 arm MJCF from the bundled manufacturer URDF.

Joint transforms, axes, inertia and visual meshes come from the URDF. The
    stand, actuator gains/armatures, gravity compensation and disabled collision geometry are simulation
assumptions, not manufacturer-validated robot or collision dynamics.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .kinematics import ArmModel, MODELS


def _inertial(parent, link):
    source = link.find('inertial')
    if source is None:
        return
    origin, inertia = source.find('origin'), source.find('inertia')
    rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')
    if rpy.shape != (3,) or not np.allclose(rpy, 0):
        raise ValueError(f'unsupported non-zero inertia frame for {link.get("name")}')
    values = [inertia.get(k) for k in ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz')]
    ET.SubElement(parent, 'inertial', pos=origin.get('xyz', '0 0 0'),
                  mass=source.find('mass').get('value'), fullinertia=' '.join(values))


def build_scene(side):
    if side not in ('left', 'right'):
        raise ValueError('side must be left or right')
    urdf = ET.parse(MODELS / 'ex001_robot.urdf').getroot()
    x1 = ArmModel(MODELS / 'ex001_robot.urdf', f'{side}_arm_joint', True)
    root = ET.Element('mujoco', model=f'quanta_x1_{side}_arm')
    ET.SubElement(root, 'compiler', angle='radian', inertiafromgeom='false')
    ET.SubElement(root, 'option', timestep='0.002', gravity='0 0 -9.81', integrator='implicitfast')
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth='1280', offheight='960')
    assets = ET.SubElement(root, 'asset')
    ET.SubElement(assets, 'texture', name='sky', type='skybox', builtin='gradient',
                  rgb1='0.80 0.87 0.93', rgb2='0.34 0.43 0.54', width='512', height='3072')
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'light', pos='0 -1 2', dir='0 0 -1', directional='true',
                  ambient='0.25 0.25 0.25', diffuse='0.65 0.65 0.65')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='2 2 0.1', rgba='0.70 0.75 0.78 1',
                  contype='0', conaffinity='0')
    ET.SubElement(world, 'geom', name='stand', type='cylinder', pos='0 0 0.15', size='0.075 0.15',
                  rgba='0.22 0.27 0.31 1', contype='0', conaffinity='0')
    base = ET.SubElement(world, 'body', name=f'{side}_arm_base_link', pos='0 0 0.3')
    mesh_files = {}

    def append_link(body, link_name):
        link = urdf.find(f"link[@name='{link_name}']")
        if link is None:
            raise ValueError(f'URDF link not found: {link_name}')
        _inertial(body, link)
        for index, v in enumerate(link.findall('visual')):
            mesh = v.find('geometry/mesh')
            if mesh is None:
                continue
            mesh_file = mesh.get('filename').split('/')[-1]
            file_path = MODELS / 'x1_meshes' / mesh_file
            if not file_path.is_file():
                raise FileNotFoundError(f'missing X1 visual mesh: {file_path}')
            asset_name = mesh_file.replace('.', '_')
            if mesh_file not in mesh_files:
                mesh_files[mesh_file] = file_path.read_bytes()
                ET.SubElement(assets, 'mesh', name=asset_name, file=mesh_file)
            origin = v.find('origin')
            kwargs = {'name': f'{link_name}_visual_{index}', 'type': 'mesh', 'mesh': asset_name,
                      'rgba': '0.60 0.64 0.68 1', 'contype': '0', 'conaffinity': '0'}
            if origin is not None:
                kwargs['pos'] = origin.get('xyz', '0 0 0')
                kwargs['euler'] = origin.get('rpy', '0 0 0')
            ET.SubElement(body, 'geom', **kwargs)

    append_link(base, f'{side}_arm_base_link')
    parent = base
    actuators = ET.SubElement(root, 'actuator')
    for i in range(1, 7):
        name, child = f'{side}_arm_joint{i}', f'{side}_arm_link{i}'
        joint = urdf.find(f"joint[@name='{name}']")
        origin = joint.find('origin')
        body = ET.SubElement(parent, 'body', name=child, pos=origin.get('xyz', '0 0 0'),
                             euler=origin.get('rpy', '0 0 0'), gravcomp='1')
        append_link(body, child)
        limits = x1.limits[i-1]
        ET.SubElement(body, 'joint', name=name, type='hinge', axis=joint.find('axis').get('xyz'),
                      range=f'{limits[0]} {limits[1]}', limited='true', damping='0.3', armature='0.015')
        effort = float(joint.find('limit').get('effort'))
        gains = (220, 220, 180, 90, 90, 50)
        damping = (20, 20, 18, 8, 8, 4)
        ET.SubElement(actuators, 'position', name=f'{name}_servo', joint=name,
                      kp=str(gains[i-1]), kv=str(damping[i-1]), ctrllimited='true',
                      ctrlrange=f'{limits[0]} {limits[1]}', forcelimited='true',
                      forcerange=f'{-effort} {effort}')
        parent = body
    ET.SubElement(parent, 'site', name='x1_j6_origin', pos='0 0 0', size='0.008', rgba='0.9 0.25 0.15 1')
    gripper = ET.SubElement(parent, 'body', name=f'{side}_arm_gripper_base_link', gravcomp='1')
    append_link(gripper, f'{side}_arm_gripper_base_link')
    for finger in ('left', 'right'):
        joint = urdf.find(f"joint[@name='{side}_arm_gripper_{finger}_joint']")
        origin = joint.find('origin')
        link_name = f'{side}_arm_gripper_{finger}_link'
        body = ET.SubElement(gripper, 'body', name=link_name, pos=origin.get('xyz', '0 0 0'),
                             euler=origin.get('rpy', '0 0 0'), gravcomp='1')
        append_link(body, link_name)
        limit = joint.find('limit')
        name = joint.get('name')
        bounds = f'{limit.get("lower")} {limit.get("upper")}'
        ET.SubElement(body, 'joint', name=name, type='slide', axis=joint.find('axis').get('xyz'),
                      range=bounds, limited='true', damping='1')
        ET.SubElement(actuators, 'position', name=name+'_servo', joint=name, kp='1000', kv='20',
                      ctrllimited='true', ctrlrange=bounds, forcelimited='true', forcerange='-20 20')
    return ET.tostring(root, encoding='unicode'), mesh_files


def arm_mount(side):
    """Fixed transform from lift_link to an arm base in the manufacturer URDF."""
    if side not in ('left', 'right'):
        raise ValueError('side must be left or right')
    urdf = ET.parse(MODELS / 'ex001_robot.urdf').getroot()
    parents = {j.find('child').get('link'): j for j in urdf.findall('joint')}
    link, transform = f'{side}_arm_base_link', np.eye(4)
    while link != 'lift_link':
        joint = parents[link]
        if joint.get('type') != 'fixed':
            raise ValueError('arm mount must be fixed relative to lift_link')
        origin = joint.find('origin')
        step = np.eye(4)
        step[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        step[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
        transform = step @ transform
        link = joint.find('parent').get('link')
    return transform


def build_dual_scene():
    """Combine the validated arm models in one world with URDF mount spacing.

    The lift frame is fixed at a visualization height of 0.75 m. No chassis,
    collision avoidance or synchronized bimanual controller is implied.
    """
    left_xml, files = build_scene('left')
    right_xml, right_files = build_scene('right')
    root, right = ET.fromstring(left_xml), ET.fromstring(right_xml)
    root.set('model', 'quanta_x1_dual_arm')
    assets, world = root.find('asset'), root.find('worldbody')
    asset_names = {a.get('name') for a in assets}
    for asset in right.find('asset'):
        if asset.get('name') not in asset_names:
            assets.append(asset)
            asset_names.add(asset.get('name'))
    files.update(right_files)
    stand = world.find("geom[@name='stand']")
    stand.set('pos', '0 0 0.375')
    stand.set('size', '0.09 0.375')
    for side, source in (('left', world), ('right', right.find('worldbody'))):
        base = source.find(f"body[@name='{side}_arm_base_link']")
        mount = arm_mount(side)
        position = mount[:3, 3] + [0, 0, .75]
        base.set('pos', ' '.join(map(str, position)))
        # MuJoCo quaternion order is w,x,y,z.
        quat = Rotation.from_matrix(mount[:3, :3]).as_quat()
        base.set('quat', ' '.join(map(str, quat[[3, 0, 1, 2]])))
        base.find(".//site[@name='x1_j6_origin']").set('name', f'{side}_x1_j6_origin')
        if side == 'right':
            world.append(base)
    root.find('actuator').extend(right.find('actuator'))
    return ET.tostring(root, encoding='unicode'), files
