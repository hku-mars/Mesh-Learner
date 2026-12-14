---
venue: IROS
year: 2025
repo: hku-mars__Mesh-Learner
url: https://github.com/hku-mars/Mesh-Learner
commit: 34b217d
paper: "Mesh-Learner: Texturing Mesh with Spherical Harmonics"
languages: C++, CUDA
ros: none
upstream_docker: prebuilt image (alexwanwan/mesh_learner, dev environment only, no Dockerfile; used as base)
replication_files: docker/Dockerfile.demo, docker/run_demo.py, docker/make_synthetic_scene.py
base_image: alexwanwan/mesh_learner@sha256:12268c568492c0a5da9572cdadd56c35bcdede43539b89a5a1e6d3338a02cf97
gpu_required: "yes"
data: synthetic (textured room mesh, 2248 triangles, 80 train + 10 test ray-traced 320x240 views, generated in the container); authors' figshare dataset not used
demo: synthetic room in Replica/M2-Mapping format -> upstream build/render fits per-triangle SH textures (1000 poses x 20 Adam steps) and renders 10 held-out views every 100 poses -> masked PSNR vs. ground truth
run_command: docker build --progress=plain -f docker/Dockerfile.demo -t osrr/hku-mars__mesh-learner:demo . && docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all --name osrr_meshl osrr/hku-mars__mesh-learner:demo
result: partial
result_detail: "Upstream binary built (CUDA 12.6, sm_86) and ran headless on GPU with EGL; synthetic scene test-view PSNR rose from 17.4 dB (after 100 poses) to 31.5-31.7 dB (500-1000 poses), renders visually match GT; [demo] RESULT: PASS in 3 min. Paper's datasets/metrics not reproduced (figshare share link not fetched)"
fixes: CMake needs CMAKE_PREFIX_PATH=/root/anaconda3 (Eigen/OpenCV only in the base image's conda env, activated via .bashrc); TORCH_CUDA_ARCH_LIST=8.6 + CMAKE_CUDA_ARCHITECTURES=86 (libtorch's fallback arch list includes sm_50, where cuCollections' atomicCAS_system/_block do not exist); chmod a+rx /root so a non-root user can load the /root libs; own data generator and config writer (all upstream configs point to the authors' local paths)
image_size: 25.3 GB (base image 24.4 GB)
build_minutes: 4
work_minutes: 85
date: "2026-12-14"
---

## Summary

Mesh-Learner learns a view-dependent spherical-harmonic (SH) texture for every triangle of a given mesh from
posed RGB images, using an OpenGL rasterisation pipeline plus custom CUDA forward/backward kernels and libtorch's
Adam (per-scene optimisation of texture coefficients, not a neural network). The repository ships no Dockerfile,
only a pointer to the authors' 13.6 GB development image `alexwanwan/mesh_learner`, whose `/root` holds libtorch
2.7.1+cu126, a Bazel-built tensorboard.cpp, Pangolin, oneTBB and an Anaconda env with Eigen/OpenCV; the
CMakeLists.txt hard-codes those `/root` paths. `docker/Dockerfile.demo` layers on that image, builds `build/render`
with `make -j3`, and runs a self-terminating demo on a synthetic scene. The method works end to end on the GPU
(EGL headless, RTX 3090): held-out-view PSNR rises from 17.4 dB to 31.5 dB and the renders match the ground truth.
The authors' dataset (figshare share link in the README) was not fetched: the link returns an AWS WAF JavaScript
challenge (HTTP 202, empty body) to curl, and the session's permission classifier blocked further automated access
attempts. So no paper scene or table number was reproduced, hence `partial`.

## Repository

- `src/MeshLearner.cu` (7.8k lines) + `include/MeshLearner.cuh`, `cuda/*.cuh`: data readers, EGL/GLEW setup,
  render and train threads, CUDA kernels, `Infer()` on test views, `main()`.
- `third_party/ReplicaSDK/PTexLib.cu`: binary PLY readers per mesh type; `third_party/cuCollections`,
  `rapidjson`, `tensorboardCpp` (prebuilt `.so`; Bazel symlinks into `/root/.cache`).
- `config/configFile.json` (read from the current directory) selects scene type (LIVO2/Replica/Blender), mesh type
  (ImMesh/Replica/Blender/M2-Mapping) and the algo/camera JSONs; all data paths point to the authors' machines.
- No tests, no sample data. The binary trains for `trainPoseCount` poses, renders the test sequence every
  `testInterval` poses (PNG files), and logs train/test PSNR only to tensorboard event files.

## Steps

1. Read README, CMakeLists and the code paths for config parsing, data reading (`ReadDataReplica`,
   `ReadPoseFileM2Mapping`, `ReadGtImage`) and the PLY reader (`PLYParseJianHengLiu`). Replica-type poses are
   camera-to-world 4x4 per line (row major, OpenCV axes); images are `*.png` in a directory (path needs a
   trailing `/`); M2-Mapping meshes are binary PLY with float xyz, uchar rgb, `list int int` triangles.
2. Dataset: `https://figshare.com/s/3a1898c06b8c99b88cc8` -> `HTTP/2 202`, `x-amzn-waf-action: challenge`, empty
   body. Attempts to reach it through the figshare API / a web fetcher were denied by the permission classifier,
   so I stopped there and generated a synthetic scene instead (`docker/make_synthetic_scene.py`: 4 x 3 x 2.5 m room
   plus a box, procedural colours, numpy ray tracer with 3x3 supersampling, mesh at 0.25 m / 0.125 m cells).
3. Pulled `alexwanwan/mesh_learner:latest` (13.6 GB compressed, 24.4 GB on disk; Ubuntu 24.04, CUDA 12.6.3, gcc 11,
   CMake 3.26). `/root/.bash_history` shows how it was built (conda base env, libtorch zip, oneTBB, glm, Pangolin).
4. Build 1: `Could not find a package configuration file provided by "Eigen3"`. Eigen 3.4 and OpenCV 4.10 exist only
   in `/root/anaconda3`, which `.bashrc` activates in interactive shells. Fix: `-DCMAKE_PREFIX_PATH=/root/anaconda3`.
5. Build 2: `open_addressing_ref_impl.cuh(1147): error: identifier "atomicCAS_system" is undefined` (8 errors).
   With no GPU visible at build time, libtorch's CMake prints "Automatic GPU detection failed. Building for common
   architectures" and adds `-gencode arch=compute_50` (also 80/86/89/90/90a). Fix: `TORCH_CUDA_ARCH_LIST=8.6` and
   `CMAKE_CUDA_ARCHITECTURES=86` (both build args). Build 3 succeeded (`render` compiled in ~2.5 min with `make -j3`).
6. Non-root: the libraries under `/root` are already world-readable, only `/root` (mode 700) blocks access; a
   `chmod a+rx /root` is enough (a first `chmod -R` over libtorch duplicated 5.6 GB into a new layer, so it was
   dropped). The demo runs as user `learner`.
7. Run 1 (1000 poses, 1 Adam step per pose, as in the Replica config): runs cleanly, geometry of the test renders
   aligns exactly with the GT (pose convention right), but colours still dark: 7.9 -> 10.3 dB. The SH coefficients
   start at zero and Adam with lr 0.0025 needs many steps. Run 2 used `perPoseTrainCnt` 20 (the Blender config uses
   50): 31.4 dB after 500 poses. Final defaults: 1000 poses x 20 steps, test every 100 poses.
8. Evaluation: the test renders are saved as `offscreen__<n>pose_<k>_end_testPose_<i>.png`; `run_demo.py` groups
   them by `<n>`, computes PSNR over rendered (non-black) pixels against the GT PNGs (same as `Infer()`), and passes
   if the final PSNR >= 25 dB and did not drop by more than 0.5 dB from the first pass.
9. All containers ran with `--cpus=3`; build used `make -j3`. GPU had no other user's process; peak 50 C.

## Result

Default `docker run` (non-root, no mounts), RTX 3090, 3 min 6 s wall time:

```
[data] mesh: 1347 vertices, 2248 triangles; 80 train / 10 test images 320x240, fx=256.0
[demo] render exit code 0
  | iboDevice size: 6744, faceNormalDevice: 6744, vboDevice: 4041, numFaces : 2248
  | [============================================>     ] 89.9% (899/1000) ETA: 16s Speed: 6.24 it/s
[demo] test pass       0pose_30_end: mean PSNR  17.42 dB over 10 views (rendered-pixel coverage 100.0%)
[demo] test pass       1pose_28_end: mean PSNR  25.35 dB over 10 views (rendered-pixel coverage 100.0%)
[demo] test pass       2pose_44_end: mean PSNR  29.67 dB over 10 views (rendered-pixel coverage 100.0%)
[demo] test pass       3pose_13_end: mean PSNR  30.36 dB over 10 views (rendered-pixel coverage 100.0%)
[demo] test pass        4pose_8_end: mean PSNR  31.26 dB over 10 views (rendered-pixel coverage 100.0%)
[demo] test pass       5pose_11_end: mean PSNR  31.74 dB over 10 views (rendered-pixel coverage 100.0%)
[demo] test pass       6pose_38_end: mean PSNR  31.72 dB over 10 views (rendered-pixel coverage 100.0%)
[demo] test pass        7pose_2_end: mean PSNR  31.60 dB over 10 views (rendered-pixel coverage 100.0%)
[demo] test pass       8pose_66_end: mean PSNR  31.54 dB over 10 views (rendered-pixel coverage 100.0%)
[demo] final test PSNR 31.54 dB (threshold 25.0 dB)
[demo] RESULT: PASS
```

A side-by-side of a held-out render and its GT was checked visually: same geometry and colours, slight blur at the
checker edges.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/hku-mars__Mesh-Learner.git
cd hku-mars__Mesh-Learner
docker build --progress=plain -f docker/Dockerfile.demo -t mesh_learner:demo .     # pulls the 13.6 GB base image
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all mesh_learner:demo
# other GPUs: --build-arg CUDA_ARCH=89 --build-arg TORCH_CUDA_ARCH_LIST=8.9
# keep outputs: -e OUT_DIR=/out -v "$PWD/out:/out" --user "$(id -u):$(id -g)"
# own data (e.g. the authors' figshare dataset): write config/ as in the repo into <work> and run
#   docker run --rm -it --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -v <data>:<data> -v <work>:/work -w /work \
#     mesh_learner:demo /opt/Mesh-Learner/build/render
```

## Limitations / notes

- Not the paper's data: no Replica / FAST-LIVO2 / Blender scene from the paper was run and no table number was
  compared. The authors' figshare link is behind a WAF JavaScript challenge for non-browser clients; a person with
  a browser can download it and use the "own data" command above.
- The synthetic scene is Lambertian (SH order 0, as in the shipped Replica/LIVO2 configs), so view-dependent
  higher-order SH and the texture-resize stage (`resizeStartStep` set beyond the run) are not exercised.
- GPU only (CUDA kernels + EGL); there is no CPU path. The base image is large (24.4 GB on disk) and is the only
  documented environment; rebuilding it from scratch would need libtorch, Bazel tensorboard.cpp, Pangolin, oneTBB.
- The binary logs PSNR only to tensorboard; the demo recomputes PSNR from the saved test renders.
