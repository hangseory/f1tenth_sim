# MLCS attribution

Adapted from [jjujjujjuny/mlcs_mpc, src/mlcs_mpc](https://github.com/jjujjujjuny/mlcs_mpc/tree/ac1e573fde413aa6df68d885ee5e867e7b07bda8/src/mlcs_mpc) at commit `ac1e573fde413aa6df68d885ee5e867e7b07bda8`. The ROS package declares MIT in [package.xml](https://github.com/jjujjujjuny/mlcs_mpc/blob/ac1e573fde413aa6df68d885ee5e867e7b07bda8/src/mlcs_mpc/package.xml) and setup.py. Credit to MLCS and the mlcs_mpc contributors.

- mocap_health.py retains the original pose health checks.
- mocap_bridge.py retains PoseKF and adapts the pose transform for rear-axle logging only.
- mocap_calibrate.py adapts the pose-only calibration utilities.
- data_logger.py adapts the original CSV fields and sampling logic for this car.

The following license applies to those components.

MIT License

Copyright (c) 2026 MLCS and mlcs_mpc contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
