"""ROS 통신(DDS) 선택(11/25: launch rmw, 환경변수 VLM_RMW)의 네트워크 없는 검사.

- 설정 XML(scripts/cyclonedds_config.py)의 내용
- 기본값이 2f1b571과 같은지: launch 환경·노드 환경, 터미널 환경(ROS Jazzy가 있는 Linux에서만)
- Fast DDS 프로필: IPC·카메라·IPC 터미널은 2f1b571에서 주소 제한(interfaceWhiteList)만 뺀 것, 옵션(dds_whitelist·VLM_DDS_WHITELIST)을 켜거나
  Jetson이면 2f1b571과 바이트까지 같음
- cyclonedds를 고르면 환경이 맞게 바뀌는지, 패키지가 없으면 알기 쉽게 멈추는지(rmw_cyclonedds_cpp는 가짜 패키지 표시로 대신함)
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
import xml.etree.ElementTree as E

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import cyclonedds_config as C  # noqa: E402

BEFORE = '2f1b571'
JAZZY = Path('/opt/ros/jazzy/setup.bash').is_file()
try:
    import launch_ros  # noqa: F401
except ImportError:
    launch_ros = None
PEER, LOCAL = '192.168.0.26', '192.168.0.99'


def tag(name):
    return '{' + C.NS + '}' + name


def old_file(name):
    """2f1b571의 파일 내용. git에서 못 꺼내면 None."""
    try:
        out = subprocess.run(['git', '-c', f'safe.directory={ROOT.as_posix()}', 'show', f'{BEFORE}:{name}'], cwd=ROOT, capture_output=True)
    except OSError:
        return None
    return out.stdout if out.returncode == 0 else None


class ConfigTests(unittest.TestCase):
    def interfaces(self, address):
        return [i.attrib for i in C.build(address).iter(tag('NetworkInterface'))]

    def test_contents(self):
        root = C.build(LOCAL)
        self.assertEqual(root.tag, tag('CycloneDDS'))
        self.assertEqual([d.attrib for d in root], [dict(Id='any')])
        text = {e.tag.split('}')[1]: e.text for e in root.iter() if e.text}
        self.assertEqual(text, dict(AllowMulticast='false', MaxMessageSize='65500B', SPDPInterval='3s'))
        self.assertEqual(self.interfaces(LOCAL), [dict(address='127.0.0.1'), dict(address=LOCAL, presence_required='false')])
        names = {e.tag.split('}')[1] for e in root.iter()}
        # rmw가 ROS_STATIC_PEERS로 만드는 것(Peers 등)과 iceoryx 설정은 쓰지 않음
        self.assertFalse(names & {'Peers', 'Peer', 'ParticipantIndex', 'MaxAutoParticipantIndex', 'SharedMemory'})
        self.assertEqual({e.tag.split('}')[1]: e.attrib for e in root.iter() if e.tag.endswith('BufferSize')},
                         dict(SocketReceiveBufferSize=dict(max='16MB'), SocketSendBufferSize=dict(max='4MB')))  # min은 없음(작으면 시작 거부)

    def test_loopback_only_once(self):
        self.assertEqual(self.interfaces('127.0.0.1'), [dict(address='127.0.0.1')])

    def test_bad_address(self):
        for bad in ('', 'eth0', '192.168.0.300', '"/><x'):
            with self.assertRaises(ValueError):
                C.build(bad)

    def test_write_and_uri(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '한글 폴더' / 'c.xml'
            value = C.write(path, LOCAL)
            self.assertEqual(value, 'file://' + str(path))  # %XX로 바꾸지 않음(CycloneDDS는 그대로 엶)
            self.assertEqual(E.parse(path).getroot().tag, tag('CycloneDDS'))
            self.assertEqual(os.listdir(path.parent), ['c.xml'])  # 쓰다 만 파일 없음
        with self.assertRaises(ValueError):
            C.uri('/tmp/a,b/c.xml')

    def test_main(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(C.main([PEER, str(Path(tmp) / 'c.xml'), LOCAL]), 0)
            self.assertIn(f'interface={LOCAL} peer={PEER}', out.getvalue())
            self.assertEqual(C.main([PEER]), 2)


class FileTests(unittest.TestCase):
    def test_lists(self):
        setup = (ROOT / 'packaging/ipc/setup_ipc.sh').read_text(encoding='utf-8')
        self.assertIn('ros-jazzy-rmw-cyclonedds-cpp', setup)
        self.assertIn('ros-jazzy-rmw-fastrtps-cpp', setup)
        self.assertIn('scripts/cyclonedds_config.py', (ROOT / 'packaging/build_ipc_bundle.py').read_text(encoding='utf-8'))
        for name in ('scripts/cyclonedds_config.py', 'scripts/ros2_link_env.sh', 'launch/vlm.launch.py', 'packaging/ipc/setup_ipc.sh'):
            self.assertNotIn(b'\r', (ROOT / name).read_bytes(), name)


FAST = '{http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles}'


def without_whitelist(data):
    """Fast DDS 프로필에서 interfaceWhiteList만 뺀 XML(비교용, 들여쓰기 정리)."""
    root = E.fromstring(data)
    for item in root.iter(FAST + 'transport_descriptor'):
        for white in item.findall(FAST + 'interfaceWhiteList'):
            item.remove(white)
    E.indent(root)
    return E.tostring(root)


def whitelist(data):
    return [a.text for a in E.fromstring(data).iter(FAST + 'address')]


def fake_prefix(tmp, *packages):
    """ament 패키지 표시만 있는 가짜 설치 경로."""
    prefix = Path(tmp) / 'prefix'
    index = prefix / 'share/ament_index/resource_index/packages'
    index.mkdir(parents=True)
    for name in packages:
        (index / name).touch()
        (prefix / 'share' / name).mkdir()
    return prefix


@unittest.skipUnless(launch_ros, 'ROS 2 launch가 있을 때만')
class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.project = Path(self.tmp.name) / 'project'  # launch가 .cache를 쓰는 곳(저장소를 건드리지 않음)
        self.project.mkdir()
        for name in ('config', 'scripts', 'src'):
            (self.project / name).symlink_to(ROOT / name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_launch(self, source, role, packages=('vlm_bridge', 'orbbec_camera'), environ=None, **args):
        """launch 파일을 실행하지 않고 start()까지. 반환: (노드 환경 또는 카메라 환경 목록, 선언 기본값)."""
        from launch import LaunchContext
        from launch.actions import DeclareLaunchArgument, GroupAction, SetEnvironmentVariable
        path = Path(self.tmp.name) / f'launch_{len(os.listdir(self.tmp.name))}.py'
        path.write_bytes(source)
        prefix = fake_prefix(tempfile.mkdtemp(dir=self.tmp.name), *packages)
        env = {k: v for k, v in os.environ.items() if k not in ('VLM_RMW', 'VLM_DDS_WHITELIST', 'RMW_IMPLEMENTATION', 'CYCLONEDDS_URI')}
        env.update(AMENT_PREFIX_PATH=f"{prefix}:{os.environ.get('AMENT_PREFIX_PATH', '/opt/ros/jazzy')}", VLM_PROJECT_ROOT=str(self.project))
        env.update(environ or {})
        out = []
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()):
            spec = importlib.util.spec_from_file_location(path.stem, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            context = LaunchContext()
            context.launch_configurations.update(dict(role=role, peer=PEER, local_ip=LOCAL, **args))
            for entity in module.generate_launch_description().entities:
                if isinstance(entity, DeclareLaunchArgument):
                    entity.execute(context)
            for action in module.start(context):
                if isinstance(action, GroupAction):
                    subs = [a for a in action.get_sub_entities() if isinstance(a, SetEnvironmentVariable)]
                    out.append({context.perform_substitution(a.name[0]): context.perform_substitution(a.value[0]) for a in subs})
                else:
                    raw = action._ExecuteLocal__process_description._Executable__env
                    out.append({context.perform_substitution(k[0] if isinstance(k, list) else k): context.perform_substitution(v[0] if isinstance(v, list) else v)
                                for k, v in raw} if not isinstance(raw, dict) else raw)
        for item in out:
            item.pop('AMENT_PREFIX_PATH', None)
        return out, dict(context.launch_configurations)

    NEW = property(lambda self: (ROOT / 'launch/vlm.launch.py').read_bytes())

    def test_default_same_as_before(self):
        old = old_file('launch/vlm.launch.py')
        if old is None:
            self.skipTest(f'git 커밋 {BEFORE}을 꺼낼 수 없음')
        for role in ('ipc', 'jetson', 'camera'):
            for environ in ({}, dict(CYCLONEDDS_URI='file:///control.xml', RMW_IMPLEMENTATION='rmw_cyclonedds_cpp')):  # 제어 쪽 환경이 있는 터미널
                before, args_before = self.run_launch(old, role, environ=environ)
                profile = self.project / f'.cache/ros2_link/fastdds_launch_{role}.xml'
                text = profile.read_bytes()
                after, args_after = self.run_launch(self.NEW, role, environ=environ)
                self.assertTrue(before)
                self.assertEqual(before, after)
                self.assertEqual(whitelist(text), [LOCAL, '127.0.0.1'])
                if role == 'jetson':
                    self.assertEqual(text, profile.read_bytes())
                else:  # 주소 제한만 빠지고 나머지(공유 메모리 16MB, userTransports 등)는 같음
                    self.assertEqual(whitelist(profile.read_bytes()), [])
                    self.assertEqual(without_whitelist(text), without_whitelist(profile.read_bytes()))
                self.assertEqual((args_after.pop('rmw'), args_after.pop('dds_whitelist'), args_after.pop('block_trigger')), ('fastrtps', 'false', ''))
                self.assertEqual(args_before, args_after)
                self.assertEqual(after[0]['RMW_IMPLEMENTATION'], 'rmw_fastrtps_cpp')
        self.assertFalse(list((self.project / '.cache/ros2_link').glob('cyclonedds*')))

    def test_whitelist_option_same_as_before(self):
        old = old_file('launch/vlm.launch.py')
        if old is None:
            self.skipTest(f'git 커밋 {BEFORE}을 꺼낼 수 없음')
        for role in ('ipc', 'jetson', 'camera'):
            profile = self.project / f'.cache/ros2_link/fastdds_launch_{role}.xml'
            before, _ = self.run_launch(old, role)
            text = profile.read_bytes()
            for how in (dict(dds_whitelist='true'), dict(environ=dict(VLM_DDS_WHITELIST='true'))):  # 실행 인자, 환경변수
                profile.unlink()
                after, _ = self.run_launch(self.NEW, role, **how)
                self.assertEqual(text, profile.read_bytes())
                for env in after:
                    env.pop('VLM_DDS_WHITELIST', None)
                self.assertEqual(before, after)
            for value in ('false', 'true'):  # Jetson은 옵션과 상관없이 제한
                self.run_launch(self.NEW, 'jetson', dds_whitelist=value)
                self.assertEqual(whitelist((self.project / '.cache/ros2_link/fastdds_launch_jetson.xml').read_bytes()), [LOCAL, '127.0.0.1'])
        self.run_launch(self.NEW, 'ipc', environ=dict(VLM_DDS_WHITELIST='true'), dds_whitelist='false')  # 인자가 환경변수보다 먼저
        self.assertEqual(whitelist((self.project / '.cache/ros2_link/fastdds_launch_ipc.xml').read_bytes()), [])
        with self.assertRaisesRegex(ValueError, 'dds_whitelist는'):
            self.run_launch(self.NEW, 'ipc', dds_whitelist='on')

    def test_cyclonedds(self):
        packages = ('vlm_bridge', 'orbbec_camera', 'rmw_cyclonedds_cpp')
        for role in ('ipc', 'jetson', 'camera'):
            for how in (dict(rmw='cyclonedds'), dict(environ=dict(VLM_RMW='cyclonedds'))):  # 실행 인자, 환경변수
                base, _ = self.run_launch(self.NEW, role, packages)
                envs, _ = self.run_launch(self.NEW, role, packages, **how)
                self.assertEqual(len(envs), len(base))
                path = self.project / f'.cache/ros2_link/cyclonedds_launch_{role}.xml'
                for env, fast in zip(envs, base):
                    self.assertEqual((env['RMW_IMPLEMENTATION'], env['CYCLONEDDS_URI']), ('rmw_cyclonedds_cpp', f'file://{path}'))
                    same = ('ROS_DOMAIN_ID', 'ROS_AUTOMATIC_DISCOVERY_RANGE', 'ROS_STATIC_PEERS', 'VLM_PROJECT_ROOT', 'PYTHONUNBUFFERED')
                    self.assertEqual({k: env[k] for k in same}, {k: fast[k] for k in same})
                    self.assertEqual((env['ROS_AUTOMATIC_DISCOVERY_RANGE'], env['ROS_STATIC_PEERS']), ('LOCALHOST', PEER))
                    changed = {k for k in {*env, *fast} if env.get(k) != fast.get(k)} - {'VLM_RMW'}
                    self.assertEqual(changed, {'RMW_IMPLEMENTATION', 'CYCLONEDDS_URI', 'FASTRTPS_DEFAULT_PROFILES_FILE', 'FASTDDS_DEFAULT_PROFILES_FILE'})
                self.assertEqual(E.tostring(E.parse(path).getroot().find(f".//{tag('Interfaces')}")[1]).count(LOCAL.encode()), 1)
                path.unlink()

    def test_argument_wins_and_bad_value(self):
        envs, _ = self.run_launch(self.NEW, 'ipc', environ=dict(VLM_RMW='cyclonedds'), rmw='fastrtps')
        self.assertEqual(envs[0]['RMW_IMPLEMENTATION'], 'rmw_fastrtps_cpp')
        with self.assertRaisesRegex(ValueError, 'rmw는'):
            self.run_launch(self.NEW, 'ipc', rmw='rmw_cyclonedds_cpp')

    def test_missing_package_message(self):
        with mock.patch.dict(os.environ, AMENT_PREFIX_PATH='/nonexistent'):
            with self.assertRaisesRegex(RuntimeError, 'ros-jazzy-rmw-cyclonedds-cpp'):
                self.run_launch(self.NEW, 'ipc', rmw='cyclonedds')


@unittest.skipUnless(JAZZY, 'ROS Jazzy가 있는 Linux에서만')
class ShellTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'vlm'
        (self.root / 'scripts').mkdir(parents=True)
        (self.root / 'scripts/cyclonedds_config.py').symlink_to(ROOT / 'scripts/cyclonedds_config.py')

    def tearDown(self):
        self.tmp.cleanup()

    def source(self, text, before='', **environ):
        """ros2_link_env.sh를 읽은 뒤의 환경(AMENT 경로 등 setup.bash가 만드는 것 포함), 반환 코드, stderr."""
        (self.root / 'scripts/ros2_link_env.sh').write_bytes(text)
        env = dict(PATH='/usr/bin:/bin', HOME=self.tmp.name, VLM_ROS_PEER=PEER, VLM_ROS_LOCAL_IP=LOCAL, **environ)
        # setup.bash 뒤에 가짜 패키지 경로를 더하려면 setup.bash보다 먼저 있는 AMENT_PREFIX_PATH에 넣는다(앞에 있던 경로는 남는다)
        run = subprocess.run(['bash', '-c', f'{before}\nsource {self.root}/scripts/ros2_link_env.sh; code=$?; echo "@@"; env -0 | sort -z | tr "\\0" "\\1"; '
                              'echo "@@$code"; declare -p task_root 2>/dev/null'], env=env, capture_output=True, text=True)
        _, body, code = run.stdout.split('@@')
        values = dict(v.split('=', 1) for v in body.strip('\n').split('\1') if '=' in v)
        return {k: v for k, v in values.items() if k not in ('_', 'SHLVL', 'PWD', 'OLDPWD')}, code.strip(), run.stderr

    NEW = property(lambda self: (ROOT / 'scripts/ros2_link_env.sh').read_bytes())

    def test_default_same_as_before(self):
        old = old_file('scripts/ros2_link_env.sh')
        if old is None:
            self.skipTest(f'git 커밋 {BEFORE}을 꺼낼 수 없음')
        profile = self.root / '.cache/ros2_link/fastdds_ethernet.xml'
        for environ in ({}, dict(CYCLONEDDS_URI='file:///control.xml', RMW_IMPLEMENTATION='rmw_cyclonedds_cpp'), dict(VLM_ROS_DOMAIN_ID='62')):
            before = self.source(old, **environ)
            text = profile.read_bytes()
            after = self.source(self.NEW, **environ)
            self.assertEqual(before, after)
            self.assertEqual((whitelist(text), whitelist(profile.read_bytes())), ([LOCAL, '127.0.0.1'], []))
            self.assertEqual(without_whitelist(text), without_whitelist(profile.read_bytes()))
            limited = self.source(self.NEW, VLM_DDS_WHITELIST='true', **environ)
            self.assertEqual(limited[0].pop('VLM_DDS_WHITELIST'), 'true')
            self.assertEqual(before, limited)
            self.assertEqual(text, profile.read_bytes())
            self.assertEqual(after[0]['RMW_IMPLEMENTATION'], 'rmw_fastrtps_cpp')
        explicit = self.source(self.NEW, VLM_RMW='fastrtps', **environ)[0]
        self.assertEqual(explicit.pop('VLM_RMW'), 'fastrtps')
        self.assertEqual(explicit, after[0])
        self.assertEqual(os.listdir(self.root / '.cache/ros2_link'), ['fastdds_ethernet.xml'])

    def test_cyclonedds(self):
        prefix = fake_prefix(self.tmp.name, 'rmw_cyclonedds_cpp')
        env, code, err = self.source(self.NEW, VLM_RMW='cyclonedds', AMENT_PREFIX_PATH=str(prefix))
        self.assertEqual((code, err), ('0', ''))
        self.assertEqual((env['RMW_IMPLEMENTATION'], env['ROS_AUTOMATIC_DISCOVERY_RANGE'], env['ROS_STATIC_PEERS'], env['ROS_DOMAIN_ID']),
                         ('rmw_cyclonedds_cpp', 'LOCALHOST', PEER, '61'))
        path = self.root / '.cache/ros2_link/cyclonedds_ethernet.xml'
        self.assertEqual(env['CYCLONEDDS_URI'], f'file://{path}')
        self.assertEqual([i.get('address') for i in E.parse(path).getroot().iter(tag('NetworkInterface'))], ['127.0.0.1', LOCAL])
        self.assertNotIn('FASTDDS_DEFAULT_PROFILES_FILE', env)

    def test_jetson_keeps_whitelist(self):
        """Jetson 표시 셋 중 하나만 있어도 제한을 건다(옵션 false여도). 표시 경로를 임시 폴더로 바꿔 흉내 낸다."""
        old = old_file('scripts/ros2_link_env.sh')
        profile = self.root / '.cache/ros2_link/fastdds_ethernet.xml'
        fake = Path(self.tmp.name) / 'fake'
        marks = {'/etc/nv_tegra_release': fake / 'a/nv_tegra_release', '/var/lib/dpkg/info/': fake / 'b/', '/proc/device-tree/model': fake / 'c/model'}
        text = self.NEW.decode('utf-8')
        for real, path in marks.items():
            self.assertEqual(text.count(real), 1, real)
            text = text.replace(real, str(path) + ('/' if real.endswith('/') else ''))
        for folder in 'abc':
            (fake / folder).mkdir(parents=True)
        self.source(text.encode())
        self.assertEqual(whitelist(profile.read_bytes()), [])
        for name, body in (('a/nv_tegra_release', b''), ('b/nvidia-l4t-core.list', b''), ('b/nvidia-l4t-core:arm64.list', b''),
                           ('c/model', b'NVIDIA Jetson Orin NX Engineering Reference Developer Kit\0')):
            (fake / name).write_bytes(body)
            for environ in ({}, dict(VLM_DDS_WHITELIST='false')):
                self.source(text.encode(), **environ)
                self.assertEqual(whitelist(profile.read_bytes()), [LOCAL, '127.0.0.1'], name)
            if old is not None:
                limited = profile.read_bytes()
                self.source(old)
                self.assertEqual(limited, profile.read_bytes())
            (fake / name).unlink()

    def test_errors_change_nothing(self):
        env, code, err = self.source(self.NEW, VLM_DDS_WHITELIST='on')
        self.assertEqual(code, '1')
        self.assertIn('VLM_DDS_WHITELIST', err)
        self.assertNotIn('RMW_IMPLEMENTATION', env)
        env, code, err = self.source(self.NEW, VLM_RMW='other')
        self.assertEqual(code, '1')
        self.assertIn('VLM_RMW', err)
        self.assertNotIn('RMW_IMPLEMENTATION', env)
        if not Path('/opt/ros/jazzy/share/rmw_cyclonedds_cpp').is_dir():
            env, code, err = self.source(self.NEW, VLM_RMW='cyclonedds')
            self.assertEqual(code, '1')
            self.assertIn('ros-jazzy-rmw-cyclonedds-cpp', err)
            self.assertNotIn('RMW_IMPLEMENTATION', env)


if __name__ == '__main__':
    unittest.main()
