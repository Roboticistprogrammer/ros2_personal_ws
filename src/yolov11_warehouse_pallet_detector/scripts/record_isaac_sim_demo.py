r"""
Record a headless Isaac Sim 6.0.0 warehouse RGB + aligned Depth sequence.

Run with Isaac Sim 6.0.0 Python:
    D:\isaacsim\isaac-sim-6.0.0\python.bat scripts\record_isaac_sim_demo.py ^
        --out D:\isaacsim\out\pallet_6dof_demo --frames 90 --res 1280x720
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
import traceback


def parse_args():
    """Parse CLI arguments for headless warehouse recording."""
    parser = argparse.ArgumentParser(
        description='Record RGB + aligned Depth warehouse pallet approach in Isaac Sim 6.0.'
    )
    parser.add_argument('--out', required=True, help='Output directory on Windows/WSL.')
    parser.add_argument('--frames', type=int, default=75, help='Number of frames to render.')
    parser.add_argument('--res', default='1280x720', help='Resolution WxH.')
    parser.add_argument('--fps', type=int, default=15, help='Target playback FPS.')
    parser.add_argument('--load-timeout', type=int, default=300)
    parser.add_argument('--drain-timeout', type=int, default=300)
    return parser.parse_known_args()[0]


def main():
    """Launch headless Isaac Sim 6.0, populate aisle pallets, and render RGB+Depth."""
    args = parse_args()
    width, height = (int(v) for v in args.res.lower().split('x'))
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    from isaacsim import SimulationApp  # noqa: E402

    simulation_app = SimulationApp({'headless': True})
    print(f'[demo] SimulationApp launched in {time.time() - t0:.1f}s', flush=True)

    report = {
        'width': width,
        'height': height,
        'fps': args.fps,
        'frames_requested': args.frames,
        'errors': [],
    }

    try:
        import isaacsim.core.experimental.utils.stage as stage_utils
        from isaacsim.storage.native import get_assets_root_path
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf
        from pxr import UsdGeom

        ctx = omni.usd.get_context()
        ctx.new_stage()
        rep.orchestrator.set_capture_on_play(False)

        rep.functional.create.xform(name='World')
        rep.functional.create.dome_light(intensity=900, parent='/World', name='DomeLight')

        root = get_assets_root_path()
        if not root:
            raise RuntimeError('Could not resolve Isaac Sim assets root path.')
        report['assets_root'] = root

        warehouse_usd = root + '/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd'
        stage_utils.add_reference_to_stage(warehouse_usd, '/World/warehouse')

        # Place foreground loaded pallets right along the open warehouse aisle
        # so an approaching AMR/forklift camera sees clear whole pallets at 2-6 m.
        pallet_usd = root + '/Isaac/Environments/Simple_Warehouse/Props/SM_PaletteA_01.usd'
        box_a_usd = root + '/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxA_01.usd'
        box_b_usd = root + '/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxB_01.usd'
        box_c_usd = root + '/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxC_01.usd'

        pallet_placements = [
            # (name, x, y, yaw_deg, box_usd)
            ('DemoPallet_0', -1.8, 0.0, 0.0, box_a_usd),
            ('DemoPallet_1', -1.8, 1.85, -12.0, box_b_usd),
            ('DemoPallet_2', -1.8, -1.85, 10.0, box_c_usd),
        ]

        stage = ctx.get_stage()
        gt_pallets = []
        for idx, (name, px, py, yaw_deg, box_usd) in enumerate(pallet_placements):
            parent_path = f'/World/{name}'
            xform = UsdGeom.Xform.Define(stage, parent_path)
            xform.AddTranslateOp().Set(Gf.Vec3d(px, py, 0.0))
            xform.AddRotateZOp().Set(float(yaw_deg))

            stage_utils.add_reference_to_stage(pallet_usd, f'{parent_path}/skid')
            box_path = f'{parent_path}/cargo_0'
            stage_utils.add_reference_to_stage(box_usd, box_path)
            box_xform = UsdGeom.Xformable(stage.GetPrimAtPath(box_path))
            box_xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.145))

            # Add a second adjacent box on top for realistic stacked pallet appearance
            box2_path = f'{parent_path}/cargo_1'
            stage_utils.add_reference_to_stage(box_b_usd, box2_path)
            box2_xform = UsdGeom.Xformable(stage.GetPrimAtPath(box2_path))
            box2_xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.25, 0.145))

            gt_pallets.append({
                'id': idx,
                'name': name,
                'world_pos': [px, py, 0.072],
                'yaw_deg': yaw_deg,
            })

        report['gt_pallets'] = gt_pallets

        deadline = time.time() + args.load_timeout
        while time.time() < deadline:
            simulation_app.update()
            status = ctx.get_stage_loading_status()
            if status[2] == 0 or status[1] >= status[2]:
                break

        # Configure camera with explicit pinhole intrinsics matching 1280x720 RGB-D camera
        focal_mm = 24.0
        horiz_aperture_mm = 36.0
        vert_aperture_mm = horiz_aperture_mm * (float(height) / float(width))
        fx = width * (focal_mm / horiz_aperture_mm)
        fy = height * (focal_mm / vert_aperture_mm)
        cx = width * 0.5
        cy = height * 0.5
        report['camera_intrinsics'] = {
            'width': width,
            'height': height,
            'fx': fx,
            'fy': fy,
            'cx': cx,
            'cy': cy,
            'k': [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0],
            'd': [0.0, 0.0, 0.0, 0.0, 0.0],
        }

        cam = rep.functional.create.camera(
            position=(4.2, 0.0, 1.05),
            look_at=(-1.8, 0.0, 0.45),
            focal_length=focal_mm,
            horizontal_aperture=horiz_aperture_mm,
            parent='/World',
            name='ForkliftCamera',
        )
        rp = rep.create.render_product(cam, (width, height), name='demo_rp')

        backend = rep.backends.get('DiskBackend')
        backend.initialize(output_dir=args.out)
        writer = rep.writers.get('BasicWriter')
        writer.initialize(backend=backend, rgb=True, distance_to_image_plane=True)
        writer.attach(rp)

        # Smooth AMR/forklift approach from X=+4.2 m to X=+0.3 m (distance 6.0 m -> 2.1 m)
        # with gentle lateral pan across all 3 foreground pallets.
        cam_poses = []
        for i in range(args.frames):
            t = float(i) / max(1, args.frames - 1)
            cam_x = 4.2 - 3.8 * t
            cam_y = 0.85 * math.sin(2.0 * math.pi * t)
            cam_z = 1.08 - 0.18 * t
            look_y = 0.45 * math.sin(2.0 * math.pi * t)
            rep.functional.modify.pose(
                cam,
                position_value=(cam_x, cam_y, cam_z),
                look_at_value=(-1.8, look_y, 0.42),
            )
            rep.orchestrator.step()
            cam_poses.append({
                'frame': i,
                'pos': [cam_x, cam_y, cam_z],
                'look_at': [-1.8, look_y, 0.42],
            })
            if (i + 1) % 15 == 0 or i == 0:
                print(f'[demo] rendered frame {i + 1}/{args.frames}', flush=True)

        report['cam_poses'] = cam_poses

        t_drain = time.time()
        while time.time() - t_drain < args.drain_timeout:
            if len(glob.glob(os.path.join(args.out, 'rgb_*.png'))) >= args.frames:
                break
            simulation_app.update()

        rep.orchestrator.wait_until_complete()
        writer.detach()
        rp.destroy()

        rgb_files = sorted(glob.glob(os.path.join(args.out, 'rgb_*.png')))
        depth_files = sorted(
            glob.glob(os.path.join(args.out, 'distance_to_image_plane_*.npy'))
        )
        report['rgb_frames'] = len(rgb_files)
        report['depth_frames'] = len(depth_files)
        print(
            f'[demo] done: {len(rgb_files)} RGB frames, {len(depth_files)} depth frames',
            flush=True,
        )
    except Exception:
        report['errors'].append(traceback.format_exc())
        print(traceback.format_exc(), flush=True)
    finally:
        report['total_s'] = round(time.time() - t0, 1)
        with open(os.path.join(args.out, 'metadata.json'), 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
        simulation_app.close()


if __name__ == '__main__':
    main()
