"""IPC 카메라·ROS 송수신·GUI를 함께 실행한다."""
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
from pathlib import Path


def generate_launch_description():
    shared = Path(get_package_share_directory('vlm_bridge'))/'launch/vlm.launch.py'
    return LaunchDescription([IncludeLaunchDescription(PythonLaunchDescriptionSource(str(shared)),
        launch_arguments={'role': 'ipc'}.items())])
