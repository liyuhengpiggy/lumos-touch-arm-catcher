"""Run the official Lumos Touch gravity-compensation mode on a Linux host."""

import argparse
import os
import signal
import socket
import sys
import time
from pathlib import Path


def run(args):
    sdk_root = args.sdk_root.resolve()
    config_dir = sdk_root / "src" / "config"
    config = config_dir / "robot_kinematics.yaml"
    model = config_dir / "FastTouchV2.SLDASM.urdf"

    if not args.execute:
        print(f"预览：CAN 接口 {args.can}，夹爪 {'禁用' if args.no_gripper else '启用'}。")
        print(f"SDK 配置：{config}")
        print("预览未连接机械臂。添加 --execute 后才会启动重力补偿。")
        return 0

    if sys.platform != "linux":
        raise RuntimeError("实机运行需要带 SocketCAN 的 Linux 主机和匹配该主机架构的官方 SDK。")
    if not (config.is_file() and model.is_file()):
        raise RuntimeError("--sdk-root 应指向包含 src/config 的官方 startouch_sdk 仓库根目录。")
    socket.if_nametoindex(args.can)

    os.chdir(sdk_root)
    import yaml
    from startouchclass import SingleArm

    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    if settings["mit_mode"]["enable_gravity_compensation"] is not True:
        raise RuntimeError(f"请在 {config} 中启用 mit_mode.enable_gravity_compensation。")

    mounting = settings["kinematics"]["mounting"]
    gravity = mounting.get("gravity_vector")
    orientation = mounting.get("mode", "upright") if gravity is None else gravity
    print(f"CAN 接口：{args.can}。配置中的安装方向或重力向量：{orientation}。", flush=True)
    print("启动和退出时托住臂体。退出请按 Ctrl+C。", flush=True)

    stop_requested = False

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    arm = None
    try:
        arm = SingleArm(can_interface_=args.can, gripper=not args.no_gripper, enable_fd_=False)
        if not stop_requested:
            arm.gravity_compensation()
            print("已请求 SDK 进入重力补偿模式。", flush=True)
        while not stop_requested:
            time.sleep(0.2)
    finally:
        if arm is not None:
            arm.cleanup()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="通过官方 SDK 启动 Lumos Touch 重力补偿。")
    parser.add_argument("--can", default="can0", help="SocketCAN 接口，默认 can0。")
    parser.add_argument("--sdk-root", type=Path, default=Path.cwd(), help="SDK 仓库根目录，默认当前目录。")
    parser.add_argument("--no-gripper", action="store_true", help="机械臂未连接夹爪时使用。")
    parser.add_argument("--execute", action="store_true", help="连接机械臂并进入补偿模式，默认只预览。")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except Exception as exc:
        print(f"重力补偿运行失败：{exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
