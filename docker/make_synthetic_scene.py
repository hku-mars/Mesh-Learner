#!/usr/bin/env python3
"""Generate a small synthetic scene in Mesh-Learner's "Replica / M2-Mapping" format.

The scene is a 4 m x 3 m x 2.5 m room with a box in the middle. Every surface
carries a procedural (smooth stripes + checker) colour pattern. The script
writes:

  <out>/mesh.ply            binary little-endian PLY (x y z float, red green blue
                            uchar, faces as "list int int"), as read by
                            PTexMesh::PLYParseJianHengLiu
  <out>/train/img/*.png     ground-truth RGB images (ray traced, 3x3 supersampled)
  <out>/train/traj.txt      one camera-to-world 4x4 matrix per line (row major,
                            OpenCV camera: x right, y down, z forward), same as
                            the Replica traj.txt files used by NICE-SLAM/M2-Mapping
  <out>/test/img/*.png, <out>/test/traj.txt   held-out views

Usage: make_synthetic_scene.py <out_dir> [--train N] [--test N] [--width W] [--height H]
"""

import argparse
import os
import struct

import cv2
import numpy as np

ROOM_MIN = np.array([-2.0, -1.5, 0.0])
ROOM_MAX = np.array([2.0, 1.5, 2.5])
BOX_MIN = np.array([-0.4, -0.4, 0.0])
BOX_MAX = np.array([0.4, 0.4, 0.8])


def surface_color(p, n):
    """Procedural Lambertian albedo (RGB in [0,1]) at points p with normals n."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    checker = ((np.floor(x * 2.0) + np.floor(y * 2.0) + np.floor(z * 2.0)) % 2).astype(np.float64)
    r = 0.45 + 0.3 * np.sin(2.1 * x + 0.7 * z) + 0.15 * checker
    g = 0.45 + 0.3 * np.sin(1.7 * y - 1.1 * z + 0.5) - 0.1 * checker
    b = 0.45 + 0.3 * np.cos(1.3 * x + 1.9 * y) + 0.1 * checker
    col = np.stack([r, g, b], axis=-1)
    # simple fixed shading per face orientation, so walls differ
    shade = 0.75 + 0.25 * np.abs(n @ np.array([0.3, 0.5, 0.81]))
    return np.clip(col * shade[..., None], 0.0, 1.0)


def ray_aabb(o, d, bmin, bmax):
    """Return (t_near, t_far, normal at near hit) for rays o + t d against an AABB."""
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t1 = (bmin - o) * inv
        t2 = (bmax - o) * inv
    tmin = np.minimum(t1, t2)
    tmax = np.maximum(t1, t2)
    t_near = tmin.max(axis=-1)
    t_far = tmax.min(axis=-1)
    axis_near = tmin.argmax(axis=-1)
    axis_far = tmax.argmin(axis=-1)
    return t_near, t_far, axis_near, axis_far


def render(c2w, fx, fy, cx, cy, w, h, ss=3):
    ys, xs = np.meshgrid(np.arange(h * ss), np.arange(w * ss), indexing="ij")
    u = (xs + 0.5) / ss - 0.5
    v = (ys + 0.5) / ss - 0.5
    dirs_c = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    d = dirs_c @ c2w[:3, :3].T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    o = np.broadcast_to(c2w[:3, 3], d.shape)

    # room: camera is inside, take the exit distance
    _, t_room, _, ax_room = ray_aabb(o, d, ROOM_MIN, ROOM_MAX)
    t = t_room
    axis = ax_room
    # box: take the entry distance if hit in front
    t_bn, t_bf, ax_b, _ = ray_aabb(o, d, BOX_MIN, BOX_MAX)
    hit_box = (t_bn <= t_bf) & (t_bn > 1e-6) & (t_bn < t)
    t = np.where(hit_box, t_bn, t)
    axis = np.where(hit_box, ax_b, axis)

    p = o + d * t[..., None]
    n = np.zeros_like(p)
    np.put_along_axis(n, axis[..., None], 1.0, axis=-1)
    col = surface_color(p, n)
    col = col.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
    return (np.clip(col, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def look_at_c2w(pos, target):
    z = target - pos
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, pos
    return m


def sample_poses(rng, n):
    poses = []
    while len(poses) < n:
        pos = rng.uniform(ROOM_MIN + [0.4, 0.4, 0.6], ROOM_MAX - [0.4, 0.4, 0.6])
        if np.all(np.abs(pos[:2]) < 0.8):
            continue
        target = rng.uniform(ROOM_MIN + 0.2, ROOM_MAX - 0.2)
        if np.linalg.norm(target - pos) < 1.0 or abs((target - pos)[2]) > 0.8 * np.linalg.norm(target - pos):
            continue
        poses.append(look_at_c2w(pos, target))
    return poses


def grid_quads(origin, e1, e2, n1, n2):
    verts, faces = [], []
    for i in range(n1 + 1):
        for j in range(n2 + 1):
            verts.append(origin + e1 * (i / n1) + e2 * (j / n2))
    for i in range(n1):
        for j in range(n2):
            a = i * (n2 + 1) + j
            b = (i + 1) * (n2 + 1) + j
            faces.append((a, b, b + 1))
            faces.append((a, b + 1, a + 1))
    return np.array(verts), np.array(faces)


def box_mesh(bmin, bmax, cell, skip_bottom=False):
    size = bmax - bmin
    parts = []
    for axis in range(3):
        a1, a2 = [k for k in range(3) if k != axis]
        for side in (0, 1):
            if skip_bottom and axis == 2 and side == 0:
                continue
            origin = bmin.copy()
            origin[axis] = bmax[axis] if side else bmin[axis]
            e1 = np.zeros(3)
            e2 = np.zeros(3)
            e1[a1] = size[a1]
            e2[a2] = size[a2]
            n1 = max(1, int(round(size[a1] / cell)))
            n2 = max(1, int(round(size[a2] / cell)))
            parts.append((grid_quads(origin, e1, e2, n1, n2), axis))
    verts, faces, normals = [], [], []
    off = 0
    for (v, f), axis in parts:
        verts.append(v)
        faces.append(f + off)
        nrm = np.zeros((len(v), 3))
        nrm[:, axis] = 1.0
        normals.append(nrm)
        off += len(v)
    return np.vstack(verts), np.vstack(faces), np.vstack(normals)


def write_ply(path, verts, faces, colors):
    with open(path, "wb") as fh:
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(verts)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            f"element face {len(faces)}\n"
            "property list int int vertex_indices\nend_header\n"
        )
        fh.write(header.encode("ascii"))
        for v, c in zip(verts, colors):
            fh.write(struct.pack("<fffBBB", float(v[0]), float(v[1]), float(v[2]), int(c[0]), int(c[1]), int(c[2])))
        for f in faces:
            fh.write(struct.pack("<iiii", 3, int(f[0]), int(f[1]), int(f[2])))


def write_split(out, name, poses, intr):
    img_dir = os.path.join(out, name, "img")
    os.makedirs(img_dir, exist_ok=True)
    with open(os.path.join(out, name, "traj.txt"), "w", encoding="ascii") as fh:
        for i, c2w in enumerate(poses):
            img = render(c2w, *intr)
            cv2.imwrite(os.path.join(img_dir, f"frame{i:06d}.png"), img[..., ::-1])
            fh.write(" ".join(f"{x:.8f}" for x in c2w.reshape(-1)) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=80)
    ap.add_argument("--test", type=int, default=10)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--cell", type=float, default=0.25, help="mesh cell size in metres")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    fx = fy = 0.8 * args.width
    intr = (fx, fy, (args.width - 1) / 2.0, (args.height - 1) / 2.0, args.width, args.height)

    rv, rf, rn = box_mesh(ROOM_MIN, ROOM_MAX, args.cell)
    bv, bf, bn = box_mesh(BOX_MIN, BOX_MAX, args.cell / 2, skip_bottom=True)
    verts = np.vstack([rv, bv])
    faces = np.vstack([rf, bf + len(rv)])
    normals = np.vstack([rn, bn])
    colors = (surface_color(verts, normals) * 255).astype(np.uint8)
    write_ply(os.path.join(args.out, "mesh.ply"), verts, faces, colors)

    write_split(args.out, "train", sample_poses(rng, args.train), intr)
    write_split(args.out, "test", sample_poses(rng, args.test), intr)
    print(f"[data] mesh: {len(verts)} vertices, {len(faces)} triangles; "
          f"{args.train} train / {args.test} test images {args.width}x{args.height}, fx={fx:.1f}")


if __name__ == "__main__":
    main()
