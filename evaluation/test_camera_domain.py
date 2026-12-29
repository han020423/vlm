"""카메라 토픽 앞머리(camera_prefix)·ROS 도메인(domain_id) 선택(12/29, 주행 카메라 다리 노드 /ai/camera·AMR-01 도메인 31)의 네트워크 없는 검사.

- launch(vlm.launch.py start()까지, 실행 안 함): 기본은 지금과 같게(도메인 61, --camera-prefix 없음 → 설정 camera.prefix /camera),
  camera_prefix:=/ai/camera·domain_id:=31이면 그 값, 환경변수 VLM_ROS_DOMAIN_ID·VLM_CAMERA_PREFIX도 받음, 젯슨은 지금 명령 그대로 61
- ipc_vlm.camera_topics: 앞머리 → 컬러·깊이·camera_info 토픽
- 터미널 환경(ipc_env.bash): 이미 있는 VLM_ROS_DOMAIN_ID는 그대로, 없으면 설정 61
ROS Jazzy가 있는 Linux에서만 launch 검사를 한다(없으면 건너뜀).
"""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.test_rmw_select import LOCAL, PEER, fake_prefix  # noqa: E402

try:
    import launch_ros  # noqa: F401
except ImportError:
    launch_ros = None


@unittest.skipIf(launch_ros is None, 'ROS Jazzy launch가 없음')
class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.project = Path(self.tmp.name) / 'project'
        self.project.mkdir()
        for name in ('config', 'scripts', 'src'):
            (self.project / name).symlink_to(ROOT / name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_launch(self, role, environ=None, **args):
        """(첫 노드 인자, 첫 노드 ROS_DOMAIN_ID, launch가 찍은 줄)."""
        from launch import LaunchContext
        from launch.actions import DeclareLaunchArgument
        prefix = fake_prefix(tempfile.mkdtemp(dir=self.tmp.name), 'vlm_bridge', 'orbbec_camera')
        env = {k: v for k, v in os.environ.items() if k not in ('VLM_ROS_DOMAIN_ID', 'VLM_CAMERA_PREFIX', 'ROS_DOMAIN_ID')}
        env.update(AMENT_PREFIX_PATH=f"{prefix}:{os.environ.get('AMENT_PREFIX_PATH', '/opt/ros/jazzy')}", VLM_PROJECT_ROOT=str(self.project))
        env.update(environ or {})
        printed = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(printed):
            spec = importlib.util.spec_from_file_location('vlm_launch_cam', ROOT / 'launch/vlm.launch.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            context = LaunchContext()
            context.launch_configurations.update(dict(role=role, peer=PEER, local_ip=LOCAL, **args))
            for entity in module.generate_launch_description().entities:
                if isinstance(entity, DeclareLaunchArgument):
                    entity.execute(context)
            node = module.start(context)[0]
            from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
            argv = [perform_substitutions(context, normalize_to_list_of_substitutions(a)) for a in node._Node__arguments]
            raw = node._ExecuteLocal__process_description._Executable__env
            nenv = raw if isinstance(raw, dict) else {context.perform_substitution(k[0] if isinstance(k, list) else k):
                                                      context.perform_substitution(v[0] if isinstance(v, list) else v) for k, v in raw}
        line = next(x for x in printed.getvalue().splitlines() if x.startswith('VLM launch:'))
        return argv, nenv['ROS_DOMAIN_ID'], line

    def test_default_is_as_before(self):
        argv, domain, line = self.run_launch('ipc', camera_source='ros')
        self.assertEqual(domain, '61')
        self.assertNotIn('--camera-prefix', argv)
        self.assertIn('camera_prefix=/camera', line)
        argv, domain, _ = self.run_launch('jetson')
        self.assertEqual(domain, '61')
        self.assertNotIn('--camera-prefix', argv)

    def test_driving_camera_and_domain_31(self):
        argv, domain, line = self.run_launch('ipc', camera_source='ros', camera_prefix='/ai/camera', domain_id='31')
        self.assertEqual(domain, '31')
        self.assertEqual(argv[argv.index('--camera-prefix') + 1], '/ai/camera')
        self.assertIn('domain=31', line)
        self.assertIn('camera_prefix=/ai/camera', line)
        argv, domain, _ = self.run_launch('ipc', environ=dict(VLM_ROS_DOMAIN_ID='31', VLM_CAMERA_PREFIX='/ai/camera'), camera_source='ros')
        self.assertEqual(domain, '31')
        self.assertEqual(argv[argv.index('--camera-prefix') + 1], '/ai/camera')
        _, domain, _ = self.run_launch('jetson', environ=dict(VLM_ROS_DOMAIN_ID='31'))
        self.assertEqual(domain, '31')
        _, domain, _ = self.run_launch('jetson', environ=dict(VLM_ROS_DOMAIN_ID='31'), domain_id='61')  # 인자가 이김
        self.assertEqual(domain, '61')

    def test_bad_domain(self):
        with self.assertRaises(ValueError):
            self.run_launch('ipc', domain_id='300')


class TopicTests(unittest.TestCase):
    def test_camera_topics(self):
        try:
            sys.path.insert(0, str(ROOT / 'scripts'))
            import ipc_vlm
        except ImportError as error:  # cv2 등 없음
            self.skipTest(str(error))
        self.assertEqual(ipc_vlm.camera_topics('/camera'), dict(topic='/camera/color/image_raw', depth_topic='/camera/depth/image_raw',
                                                                info_topic='/camera/color/camera_info'))
        self.assertEqual(ipc_vlm.camera_topics('/ai/camera')['depth_topic'], '/ai/camera/depth/image_raw')

    @unittest.skipIf(sys.platform == 'win32' or not Path('/usr/bin/python3').exists(), 'Linux bash·/usr/bin/python3 필요')
    def test_terminal_env_keeps_domain(self):
        """ipc_env.bash를 임시 폴더(같은 구조, 설정은 저장소 것)에 두고 ROS 쪽 source 두 줄만 뺀 채 불러 VLM_ROS_DOMAIN_ID를 본다."""
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / 'scripts'
            scripts.mkdir()
            (Path(tmp) / 'config').symlink_to(ROOT / 'config')
            text = (ROOT / 'packaging/ipc/scripts/ipc_env.bash').read_text(encoding='utf-8')
            kept = [line for line in text.splitlines() if not line.startswith('source "$vlm_ipc_root/')]
            self.assertEqual(len(text.splitlines()) - len(kept), 2)
            (scripts / 'ipc_env.bash').write_text('\n'.join(kept) + '\n', encoding='utf-8')
            for given, want in ((None, '61'), ('31', '31')):
                env = {k: v for k, v in os.environ.items() if k != 'VLM_ROS_DOMAIN_ID'}
                if given:
                    env['VLM_ROS_DOMAIN_ID'] = given
                out = subprocess.run(['bash', '-c', f'source {scripts / "ipc_env.bash"} && echo "$VLM_ROS_DOMAIN_ID"'], env=env,
                                     capture_output=True, text=True)
                self.assertEqual(out.stdout.strip(), want, out.stderr)


if __name__ == '__main__':
    unittest.main()
