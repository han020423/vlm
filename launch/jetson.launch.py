"""Jetson ROS 수신기와 기존 가상환경의 VLM 작업자를 실행한다."""
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
from pathlib import Path


def generate_launch_description():
    shared = Path(get_package_share_directory('vlm_bridge'))/'launch/vlm.launch.py'
    return LaunchDescription([IncludeLaunchDescription(PythonLaunchDescriptionSource(str(shared)),
        launch_arguments={'role': 'jetson'}.items())])
