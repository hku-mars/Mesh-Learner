#!/usr/bin/env python3
"""Headless Mesh-Learner demo on a synthetic scene (GPU required).

1. make_synthetic_scene.py writes a textured room mesh plus ray-traced train/test
   views in the Replica (M2-Mapping mesh) format that Mesh-Learner reads.
2. A config/ tree for SCENE_TYPE_REPLICA + MESH_TYPE_M2_MAPPING is written to a
   work directory and the upstream binary (build/render) is run there; it fits the
   spherical-harmonic textures with Adam for DEMO_STEPS poses and renders the
   held-out test views every DEMO_TEST_INTERVAL poses.
3. The saved test renders are compared with the ground-truth test images (PSNR over
   the rendered pixels, as Mesh-Learner's own Infer() does).

Environment variables:
  OUT_DIR             output directory (default: a new temporary directory)
  MESH_LEARNER_BIN    path of the render binary (default /opt/Mesh-Learner/build/render)
  DEMO_STEPS          training poses (trainPoseCount, default 1000)
  DEMO_PER_POSE       optimiser steps per pose (perPoseTrainCnt, default 20)
  DEMO_TEST_INTERVAL  test interval in poses (default 100)
  DEMO_TRAIN / DEMO_TEST  number of train / test views (default 80 / 10)
  DEMO_TIMEOUT        seconds before the run is stopped (default 1800)
  DEMO_MIN_PSNR       PASS threshold on the final test PSNR in dB (default 25)
"""

import glob
import json
import math
import os
import re
import subprocess
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GT_W, GT_H = 320, 240


def env_int(name, default):
    return int(os.environ.get(name, default))


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


def write_configs(work, data, out):
    cfg = os.path.join(work, "config")
    os.makedirs(cfg, exist_ok=True)
    fx = 0.8 * GT_W
    write_json(os.path.join(cfg, "camera.json"), {
        "fx": fx, "fy": fx, "cx": (GT_W - 1) / 2.0, "cy": (GT_H - 1) / 2.0, "scaleFactor": 2.0})
    algo = {
        "shOrder": 0, "gtW": GT_W, "gtH": GT_H, "renderW": 2 * GT_W, "renderH": 2 * GT_H,
        "perPoseTrainCnt": env_int("DEMO_PER_POSE", 20), "schedulerPatience": 4000,
        "invDistFactorEdge": 0.9, "invDistFactorCorner": 0.8,
        "maxTexWH": 40, "trainPoseCount": env_int("DEMO_STEPS", 1000),
        "shDensity": 0.08, "shDensityMax": 0.0001, "gaussianCoeffEWA": 2.0,
        "resizeStartStep": 1000000, "resizePatience": 3, "resizeReturnCntMax": 2,
        "resizeConvergeThreshold": 0.1, "resizeTriangleEdgeMinLen": 0.001,
        "resizeDepthThreshold": 50.0, "texResizeInterval": 4000,
        "testInterval": env_int("DEMO_TEST_INTERVAL", 100),
        "varThresholdPSNR": 0.01, "densityUpdateStep": 0.002, "densityUpdateStepInner": 0.001,
        "L1lossThreshold": 0.001,
        "saveDir": os.path.join(out, "saved"), "tensorboardDir": os.path.join(out, "tensorboard") + "/",
        "experimentName": "_synthetic_room_",
        "gtPosePath": os.path.join(data, "train", "traj.txt"),
        "gtImageDir": os.path.join(data, "train", "img") + "/",
        "meshPath": os.path.join(data, "mesh.ply"),
        "highOrderSHLrMultiplier": 1.0,
        "evalSequencePath": os.path.join(data, "train", "traj.txt"),
        "evalImgPath": os.path.join(data, "train", "img") + "/",
        "testSequencePath": os.path.join(data, "test", "traj.txt"),
        "testGtimgPath": os.path.join(data, "test", "img") + "/",
        "printPixX": 100, "printPixY": 100, "printGradTexId": 27,
        "isRenderingMode": 0, "savedJsonPath": "", "savedBinPath": "", "RenderingPosePath": "",
        "ConvergedSaveInterval": 100000,
    }
    write_json(os.path.join(cfg, "algo.json"), algo)
    write_json(os.path.join(cfg, "configFile.json"), {
        "cameraConfigGtPath": "config/camera.json", "algoConfigPath": "config/algo.json",
        "sceneType": 1, "meshType": 3})
    os.makedirs(algo["saveDir"], exist_ok=True)
    os.makedirs(algo["tensorboardDir"], exist_ok=True)


def psnr_masked(pred, gt):
    mask = pred.sum(axis=-1) > 0
    if not mask.any():
        return float("nan"), 0.0
    diff = pred[mask].astype(np.float64) - gt[mask].astype(np.float64)
    mse = np.mean(diff ** 2)
    return 10.0 * math.log10(255.0 ** 2 / max(mse, 1e-12)), float(mask.mean())


def evaluate(out, data):
    gts = sorted(glob.glob(os.path.join(data, "test", "img", "*.png")))
    pat = re.compile(r"offscreen__(\d+pose_\d+_end)_testPose_(\d+)\.png$")
    passes = {}
    for path in glob.glob(os.path.join(out, "saved", "*", "offscreen__*_testPose_*.png")):
        m = pat.search(os.path.basename(path))
        if m:
            passes.setdefault(m.group(1), {})[int(m.group(2))] = path
    results = []
    for key, files in passes.items():
        vals, covs = [], []
        for i, gt_path in enumerate(gts):
            if i not in files:
                continue
            p, c = psnr_masked(cv2.imread(files[i]), cv2.imread(gt_path))
            vals.append(p)
            covs.append(c)
        if vals:
            mtime = max(os.path.getmtime(f) for f in files.values())
            results.append((mtime, key, float(np.mean(vals)), float(np.mean(covs)), len(vals)))
    results.sort()
    return results


def main():
    out = os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="mesh_learner_demo_")
    os.makedirs(out, exist_ok=True)
    data = os.path.join(out, "data")
    work = os.path.join(out, "work")
    binary = os.environ.get("MESH_LEARNER_BIN", "/opt/Mesh-Learner/build/render")
    print(f"[demo] output directory: {out}", flush=True)

    subprocess.run([sys.executable, os.path.join(HERE, "make_synthetic_scene.py"), data,
                    "--train", str(env_int("DEMO_TRAIN", 80)), "--test", str(env_int("DEMO_TEST", 10)),
                    "--width", str(GT_W), "--height", str(GT_H)], check=True)
    write_configs(work, data, out)

    log_path = os.path.join(out, "render.log")
    print(f"[demo] running {binary} (log: {log_path})", flush=True)
    timed_out = False
    with open(log_path, "w", encoding="utf-8") as log:
        try:
            proc = subprocess.run([binary], cwd=work, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=env_int("DEMO_TIMEOUT", 1800), check=False)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out, rc = True, -1
    print(f"[demo] render exit code {rc}{' (timeout)' if timed_out else ''}", flush=True)
    with open(log_path, encoding="utf-8", errors="replace") as log:
        lines = log.read().splitlines()
    for line in lines:
        if any(k in line for k in ("get gt images", "traj pose size", "numFaces", "start infer", "LoadMeshData")):
            print("  | " + line.strip()[:160])
    if rc != 0:
        print("[demo] last log lines:")
        for line in lines[-15:]:
            print("  | " + line[:200])

    results = evaluate(out, data)
    for _, key, psnr, cov, n in results:
        print(f"[demo] test pass {key:>18}: mean PSNR {psnr:6.2f} dB over {n} views "
              f"(rendered-pixel coverage {100 * cov:5.1f}%)")
    min_psnr = float(os.environ.get("DEMO_MIN_PSNR", 25))
    ok = rc == 0 and len(results) >= 1 and results[-1][2] >= min_psnr
    if len(results) >= 2:  # converged or still improving, not diverging
        ok = ok and results[-1][2] >= results[0][2] - 0.5
    final = f"{results[-1][2]:.2f} dB" if results else "n/a"
    print(f"[demo] final test PSNR {final} (threshold {min_psnr} dB)")
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
