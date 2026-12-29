"""장비별 설정을 읽어 ROS 노드를 직접 실행하고 종료까지 관리한다."""
import importlib.util
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as E

from ament_index_python.packages import PackageNotFoundError, get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable, UnsetEnvironmentVariable)
from launch.event_handlers import OnProcessIO
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# amr_detection의 start_camera:=true와 같은 드라이버 설정이다. 두 프로그램이 이 한 곳의
# 카메라 토픽을 함께 구독하므로 해상도·정렬 값은 여기서만 바꾼다.
CAMERA_ARGS = {'depth_registration': 'true', 'align_mode': 'SW', 'align_target_stream': 'COLOR',
               'enable_color': 'true', 'enable_depth': 'true', 'enable_frame_sync': 'true',
               'depth_colorizer_mode': 'none', 'enable_point_cloud': 'false',
               'enable_color_undistortion': 'true',
               'color_width': '640', 'color_height': '480', 'color_fps': '30',
               'depth_width': '640', 'depth_height': '480', 'depth_fps': '30',
               # AMR에 뒤집어 단 카메라를 드라이버에서 정방향으로 돌린다(컬러·깊이·camera_info K 함께).
               # 컬러가 MJPG면 드라이버가 회전을 조용히 무시하므로 RGB여야 한다(USB 3 직결, 약 46MB/s).
               # 2026-10-23 시험: 30Hz 유지, K cx 321.42→317.58·cy 239.09→239.91, amr image_rotation_deg 0과 짝.
               'color_format': 'RGB', 'color_rotation': '180', 'depth_rotation': '180',
               # 2026-10-26 amr 시험(사용자 지시로 추가): 깊이 시간 필터(드라이버 기본 weight 0.4, diff 0.1).
               # 고정 장면에서 깊이 떨림 3~4m 2.5→1.4cm, 4~5m 4.5→2.3cm, 카메라 속도 영향 없음.
               # 잔상: 사람이 지나간 기록(1초 1장)에서 1초 이상 남는 잔상 없음(0.1~0.3초 수준은 미확인).
               # 사용자 확인 후 유지 결정. 문제 있으면 이 줄을 빼면 원래대로.
               'enable_temporal_filter': 'true'}


def cyclonedds_env(env, root, role, address):
    """rmw:=cyclonedds(11/25): 같은 도메인·상대 주소로 CycloneDDS를 쓰는 환경. 설정 파일은 scripts/cyclonedds_config.py가 만든다."""
    try:
        get_package_prefix('rmw_cyclonedds_cpp')
    except PackageNotFoundError:
        raise RuntimeError('rmw:=cyclonedds에는 rmw_cyclonedds_cpp가 필요합니다: sudo apt install ros-jazzy-rmw-cyclonedds-cpp') from None
    spec=importlib.util.spec_from_file_location('cyclonedds_config',root/'scripts/cyclonedds_config.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out={k:v for k,v in env.items() if k not in ('FASTRTPS_DEFAULT_PROFILES_FILE','FASTDDS_DEFAULT_PROFILES_FILE')}
    out.update(RMW_IMPLEMENTATION='rmw_cyclonedds_cpp',
               CYCLONEDDS_URI=module.write(root/f'.cache/ros2_link/cyclonedds_launch_{role}.xml',address))
    return out


def start(context):
    """환경 설정을 자식 노드에만 적용해 다른 ROS/VLM 실행에 섞이지 않게 한다."""
    def value(name):
        return LaunchConfiguration(name).perform(context)
    role = value('role')
    if role not in ('ipc', 'jetson', 'camera'):
        raise ValueError('role은 ipc / jetson / camera 중 하나여야 합니다.')
    root = Path(value('project_root')).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f'프로젝트 경로를 확인하세요: {root}')
    config = Path(value('config')).expanduser() if value('config') else root/'config/ipc_vlm.json'
    if not config.is_absolute():
        config = root/config
    settings = json.loads(config.read_text(encoding='utf-8'))
    # 카메라 드라이버는 IPC에서 실행되므로 IPC와 같은 상대 주소·인터페이스를 쓴다.
    peer = str(ipaddress.IPv4Address(value('peer') or settings['network'][('ipc' if role=='camera' else role)+'_peer']))
    # 도메인(12/29): launch domain_id > 환경변수 VLM_ROS_DOMAIN_ID > 설정 network.domain_id(61). AMR-01 31, AMR-02 61
    domain = int(value('domain_id') or os.environ.get('VLM_ROS_DOMAIN_ID') or settings['network']['domain_id'])
    if not 0 <= domain <= 232:
        raise ValueError('ROS domain_id는 0~232 범위여야 합니다.')
    route = subprocess.check_output(['ip','-4','route','get',peer],text=True).split()
    address = str(ipaddress.IPv4Address(value('local_ip') or route[route.index('src')+1]))
    ns = 'http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles'
    E.register_namespace('',ns)
    xml = E.Element('{'+ns+'}profiles')
    def child(parent,name,text=None,**attrs):
        entry=E.SubElement(parent,'{'+ns+'}'+name,attrs)
        entry.text=text
        return entry
    descriptors=child(xml,'transport_descriptors')
    transport=child(descriptors,'transport_descriptor')
    child(transport,'transport_id','vlm_ethernet_udp')
    child(transport,'type','UDPv4')
    whitelist=value('dds_whitelist').lower()
    if whitelist not in ('true','false'):
        raise ValueError('dds_whitelist는 true 또는 false여야 합니다.')
    # 주소 제한(11/25): IPC·카메라는 기본으로 걸지 않는다. 걸면 같은 PC의 CycloneDDS(제어)와 양방향으로 통하지 않았다(IPC 시험).
    # Jetson은 늘 건다(예전과 같음).
    if role=='jetson' or whitelist=='true':
        white=child(transport,'interfaceWhiteList')
        child(white,'address',address)
        # 같은 장비의 카메라·인식 노드는 localhost 탐색과 공유 메모리로 영상을 받는다.
        child(white,'address','127.0.0.1')
    shm=child(descriptors,'transport_descriptor')
    child(shm,'transport_id','vlm_local_shm')
    child(shm,'type','SHM')
    # 기본 512KB 세그먼트로는 640×480 RGB 한 장(약 0.9MB)도 공유 메모리로 보낼 수 없다.
    child(shm,'segment_size','16777216')
    rtps=child(child(xml,'participant',profile_name='vlm_ethernet',is_default_profile='true'),'rtps')
    users=child(rtps,'userTransports')
    child(users,'transport_id','vlm_local_shm')
    child(users,'transport_id','vlm_ethernet_udp')
    child(rtps,'useBuiltinTransports','false')
    network_dir=root/'.cache/ros2_link'
    network_dir.mkdir(parents=True,exist_ok=True)
    profile=network_dir/f'fastdds_launch_{role}.xml'
    temporary=profile.with_suffix(f'.{os.getpid()}.tmp')
    E.indent(xml)
    E.ElementTree(xml).write(temporary,encoding='utf-8',xml_declaration=True)
    temporary.replace(profile)
    env={'VLM_PROJECT_ROOT':str(root),'PYTHONUNBUFFERED':'1','ROS_DOMAIN_ID':str(domain),
         'RMW_IMPLEMENTATION':'rmw_fastrtps_cpp','ROS_AUTOMATIC_DISCOVERY_RANGE':'LOCALHOST',
         'ROS_STATIC_PEERS':peer,
         'FASTRTPS_DEFAULT_PROFILES_FILE':str(profile),'FASTDDS_DEFAULT_PROFILES_FILE':str(profile)}
    rmw=value('rmw')
    if rmw not in ('fastrtps','cyclonedds'):
        raise ValueError('rmw는 fastrtps 또는 cyclonedds여야 합니다.')
    if rmw=='cyclonedds':
        env=cyclonedds_env(env,root,role,address)
        print(f"VLM launch: rmw=cyclonedds {env['CYCLONEDDS_URI']}",flush=True)
    output_mode=value('output_mode')
    if output_mode not in ('states','sentence','append_summary'):
        raise ValueError('output_mode는 states / sentence / append_summary 중 하나여야 합니다.')
    query_set=value('query_set')
    if query_set not in ('path512_v2','vlm_amr_v1','vlm_amr_v2','vlm_path'):
        raise ValueError('query_set는 path512_v2 / vlm_amr_v1 / vlm_amr_v2 / vlm_path 중 하나여야 합니다.')
    rotation=value('camera_rotation')
    if rotation not in ('0','180'):
        raise ValueError('camera_rotation은 0(바로 단 카메라) 또는 180(뒤집어 단 카메라)이어야 합니다.')
    if role!='camera' and rotation!='180':
        raise ValueError('camera_rotation은 카메라 launch(role=camera)에서만 지정합니다.')
    if role=='camera':
        if output_mode!='states' or value('camera_source') or value('object_context')!='off' \
                or value('detections_enable').lower()!='false' or query_set!='path512_v2':
            raise ValueError('output_mode는 Jetson, camera_source는 IPC launch에서 지정합니다.')
        # AMR마다 카메라 장착 방향이 달라 회전만 launch 인자로 고른다(기본 180 = CAMERA_ARGS 그대로).
        camera_args=dict(CAMERA_ARGS, color_rotation=rotation, depth_rotation=rotation)
        print(f'VLM launch: role=camera domain={domain} interface={address} peer={peer} '
              f"color={CAMERA_ARGS['color_width']}x{CAMERA_ARGS['color_height']} rotation={rotation}",flush=True)
        driver=Path(get_package_share_directory('orbbec_camera'))/'launch/gemini_330_series.launch.py'
        # 환경은 이 그룹의 드라이버 프로세스에만 적용한다.
        return [GroupAction([*[SetEnvironmentVariable(k,v) for k,v in env.items()],
                             UnsetEnvironmentVariable('ROS_LOCALHOST_ONLY'),
                             IncludeLaunchDescription(PythonLaunchDescriptionSource(str(driver)),
                                                      launch_arguments=camera_args.items())],scoped=True)]
    args=['--config',str(config),'--duration',value('duration')]
    if value('output_dir'):
        args += ['--output-dir',value('output_dir')]
    if value('topic_prefix'):
        args += ['--topic-prefix',value('topic_prefix')]
    object_context=value('object_context')
    if object_context not in ('off','text'):
        raise ValueError('object_context는 off 또는 text여야 합니다.')
    detections=value('detections_enable').lower()
    if detections not in ('true','false'):
        raise ValueError('detections_enable는 true 또는 false여야 합니다.')
    depth=value('depth_enable').lower()
    if depth not in ('true','false'):
        raise ValueError('depth_enable는 true 또는 false여야 합니다.')
    if role!='ipc' and depth=='true':
        raise ValueError('depth_enable는 IPC launch에서 지정합니다.')
    if role=='jetson':
        args += ['--output-mode',output_mode,'--object-context',object_context,
                 '--object-context-queries',value('object_context_queries'),'--query-set',query_set]
        if value('detections_source') not in ('detections','objects'):
            raise ValueError('detections_source는 detections 또는 objects여야 합니다.')
        args += ['--detections-source',value('detections_source')]
        if value('category_once') not in ('','on','off'):
            raise ValueError('category_once는 on 또는 off여야 합니다.')
        if value('category_once'):
            args += ['--category-once',value('category_once')]
        if value('camera_source') or detections=='true':
            raise ValueError('camera_source·detections_enable는 IPC launch에서 지정합니다.')
        if query_set!='path512_v2' and (output_mode!='states' or object_context!='off'):
            raise ValueError(f'query_set {query_set}은 output_mode states, object_context off에서만 씁니다.')
    elif output_mode!='states' or object_context!='off' or query_set!='path512_v2':
        raise ValueError('output_mode·object_context·query_set는 Jetson launch에서 지정합니다.')
    if role=='ipc' and detections=='true':
        args.append('--detections')
    if role=='ipc' and depth=='true':
        args.append('--depth')
    if value('amr_box_mode'):
        if role!='ipc' or value('amr_box_mode') not in ('paired','latest'):
            raise ValueError('amr_box_mode는 IPC launch에서 paired 또는 latest로 지정합니다.')
        args.extend(['--amr-box-mode',value('amr_box_mode')])
    if value('display_sync'):
        if role!='ipc' or value('display_sync') not in ('amr','latest'):
            raise ValueError('display_sync는 IPC launch에서 amr 또는 latest로 지정합니다.')
        args.extend(['--display-sync',value('display_sync')])
    if value('block_trigger') not in ('','stop','path_block'):
        raise ValueError('block_trigger는 stop 또는 path_block이어야 합니다.')
    if role=='ipc' and value('block_trigger'):
        args.extend(['--block-trigger',value('block_trigger')])
    if value('objects_source') not in ('','depth','ipc'):
        raise ValueError('objects_source는 depth 또는 ipc여야 합니다.')
    if role=='ipc' and value('objects_source'):
        args.extend(['--objects-source',value('objects_source')])
    if value('record_enable').lower()=='true':
        if role!='ipc':
            raise ValueError('record_enable은 IPC launch에서 지정합니다.')
        args.append('--record')
    if value('registry_path'):
        if role!='ipc':
            raise ValueError('registry_path는 IPC launch에서 지정합니다.')
        args += ['--registry',value('registry_path')]
    if role=='ipc':
        if value('device'):
            args += ['--device',value('device')]
        if value('camera_prefix'):
            args += ['--camera-prefix',value('camera_prefix')]
        if value('camera_source'):
            if value('camera_source') not in ('v4l2','ros'):
                raise ValueError('camera_source는 v4l2 또는 ros여야 합니다.')
            args += ['--camera-source',value('camera_source')]
        for name in ('headless','snapshot'):
            flag=value(name).lower()
            if flag not in ('true','false'):
                raise ValueError(f'{name}는 true 또는 false여야 합니다.')
            if flag=='true':
                args.append('--'+name)
    print(f'VLM launch: role={role} domain={domain} interface={address} peer={peer}'
          +(f' output_mode={output_mode} query_set={query_set}' if role=='jetson' else '')
          +(f" camera_prefix={value('camera_prefix') or settings['camera'].get('prefix') or '/camera'}" if role=='ipc' else ''),flush=True)
    node_env=dict(os.environ)
    node_env.pop('ROS_LOCALHOST_ONLY',None)
    node_env.update(env)
    def exited(event, context):
        if event.returncode != 0:
            raise RuntimeError(f'{role} 프로그램 비정상 종료: {event.returncode}')
        return [EmitEvent(event=Shutdown(reason=f'{role} 프로그램 종료'))]
    nodes=[Node(package='vlm_bridge',executable=role+'_vlm.py',arguments=args,
                env=node_env,cwd=str(root),output='screen',
                sigterm_timeout='15',sigkill_timeout='5',
                on_exit=exited)]
    objects=value('objects_enable').lower()
    if objects not in ('true','false'):
        raise ValueError('objects_enable는 true 또는 false여야 합니다.')
    if objects=='true':
        if role!='jetson':
            raise ValueError('objects_enable는 Jetson launch에서 지정합니다.')
        params=Path(value('objects_config')).expanduser() if value('objects_config') else root/'config/jetson_objects.yaml'
        # 물체 노드는 VLM과 별도 프로세스다. 멈춰도 VLM과 launch는 계속된다.
        nodes.append(Node(package='vlm_bridge',executable='jetson_objects.py',name='jetson_objects',
                          parameters=[str(params if params.is_absolute() else root/params)]
                                     +([{'objects_source':value('objects_source')}] if value('objects_source') else []),
                          env=node_env,cwd=str(root),output='screen',sigterm_timeout='5',sigkill_timeout='5'))
    situation=value('situation_enable').lower()
    if situation not in ('true','false'):
        raise ValueError('situation_enable는 true 또는 false여야 합니다.')
    if situation=='true':
        if role!='jetson':
            raise ValueError('situation_enable는 Jetson launch에서 지정합니다.')
        # 큰 VLM(4B) 상황 판단도 별도 프로세스다. 멈춰도 2B VLM과 launch는 계속된다.
        situation_args=['--config',str(config),'--duration',value('duration')]
        if value('topic_prefix'):
            situation_args += ['--topic-prefix',value('topic_prefix')]
        if value('situation_interval'):
            situation_args += ['--interval',value('situation_interval')]
        if value('situation_schedule'):
            if value('situation_schedule') not in ('tick','continuous'):
                raise ValueError('situation_schedule는 tick 또는 continuous여야 합니다.')
            situation_args += ['--schedule',value('situation_schedule')]
        if value('block_prompt'):
            if value('block_prompt') not in ('scene','stop_fact','stop_fact2'):
                raise ValueError('block_prompt는 scene, stop_fact 또는 stop_fact2여야 합니다.')
            situation_args += ['--block-prompt',value('block_prompt')]
        nodes.append(Node(package='vlm_bridge',executable='jetson_situation.py',name='jetson_situation',arguments=situation_args,
                          env=node_env,cwd=str(root),output='screen',sigterm_timeout='15',sigkill_timeout='5'))
    # 11/20: 화면 4B 칸도 한국어로 보이도록 IPC에서는 기본으로 켠다(모델이 없으면 영어 그대로 넘김).
    translate=value('translate_ko').lower() or ('true' if role=='ipc' else 'false')
    if translate not in ('true','false'):
        raise ValueError('translate_ko는 true 또는 false여야 합니다.')
    if translate=='true':
        if role!='ipc':
            raise ValueError('translate_ko는 IPC launch에서 지정합니다.')
        # 4B 영어 문장에 한국어(*_ko)를 붙여 <prefix>/event_ko로, 화면 4B 칸 번역은 <prefix>/situation_ko로 내는 노드(11/20, quickmt 추가 학습 모델, CPU).
        translate_args=['--config',str(config),'--duration',value('duration')]
        if value('topic_prefix'):
            translate_args += ['--topic-prefix',value('topic_prefix')]
        nodes.append(Node(package='vlm_bridge',executable='event_translator.py',name='event_translator',arguments=translate_args,
                          env=node_env,cwd=str(root),output='screen',sigterm_timeout='10',sigkill_timeout='5'))
    if value('acs_url'):
        if role!='ipc':
            raise ValueError('acs_url은 IPC launch에서 지정합니다.')
        # IPC 이벤트(<prefix>/event)를 ACS로 HTTP POST(JSON)하는 노드(11/17, ACS 형식 정해지기 전 시험판).
        acs_args=['--acs-url',value('acs_url'),'--config',str(config),'--duration',value('duration'),
                  '--in-topic','event_ko' if translate=='true' else 'event',
                  '--manufacturer',value('acs_manufacturer'),'--serial-number',value('acs_serial_number'),
                  '--acs-token-file',value('acs_token_file'),'--schema',value('acs_schema')]
        if value('topic_prefix'):
            acs_args += ['--topic-prefix',value('topic_prefix')]
        nodes.append(Node(package='vlm_bridge',executable='event_forwarder.py',name='event_forwarder',arguments=acs_args,
                          env=node_env,cwd=str(root),output='screen',sigterm_timeout='10',sigkill_timeout='5'))
    thermal=value('thermal_enable').lower()
    if thermal not in ('true','false'):
        raise ValueError('thermal_enable는 true 또는 false여야 합니다.')
    if role=='jetson' and thermal=='true':
        # 온도·팬·전력 기록(11/13). 결과 폴더 thermal_<시각>/thermal.jsonl, /diagnostics jetson_thermal.
        nodes.append(Node(package='vlm_bridge',executable='jetson_thermal.py',name='jetson_thermal',
                          arguments=['--duration',value('duration')],
                          env=node_env,cwd=str(root),output='screen',sigterm_timeout='5',sigkill_timeout='5'))
    llm=value('llm_enable').lower()
    if llm not in ('true','false'):
        raise ValueError('llm_enable는 true 또는 false여야 합니다.')
    if llm=='true':
        if role!='jetson':
            raise ValueError('llm_enable는 Jetson launch에서 지정합니다.')
        # 12/09: 상태 안내 LLM 노드(amr_llm_msgs GenerateText 액션). VLM과 같은 환경이지만
        #  - 꺼져도 launch 전체를 끄지 않는다(on_exit 없음, jetson_vlm만 Shutdown 연결)
        #  - VLM 준비(MODEL_READY, 4B를 켰으면 SITUATION_READY까지) 뒤에 시작한다(llm_wait_ready:=false면 바로)
        #  - 화면 대신 로그 파일(~/.ros/log 와 결과 폴더 llm_<시각>/)
        #  - 두 번 켜짐은 노드가 막는다(.cache/ipc_vlm/llm.lock)
        llm_args=[]
        for name,flag in (('llm_model','--model'),('llm_engines','--engines')):
            if value(name):
                llm_args += [flag,value(name)]
        llm_node=Node(package='vlm_bridge',executable='jetson_llm.py',name='jetson_llm',arguments=llm_args,
                      env=node_env,cwd=str(root),output='log',sigterm_timeout='10',sigkill_timeout='5')
        wait=value('llm_wait_ready').lower()!='false'
        if not wait:
            nodes.append(llm_node)
        else:
            want={'MODEL_READY'}|({'SITUATION_READY'} if situation=='true' else set())
            seen,started=set(),[]
            def on_io(event):
                text=event.text.decode(errors='ignore') if isinstance(event.text,bytes) else str(event.text)
                seen.update(w for w in want if w in text)
                if seen>=want and not started:
                    started.append(True)
                    print('[vlm.launch] VLM 준비됨 → 상태 안내 LLM 노드 시작',flush=True)
                    return [llm_node]
                return None
            targets=[n for n in nodes if getattr(n,'node_executable','') in ('jetson_vlm.py','jetson_situation.py')]
            for t in targets:
                nodes.append(RegisterEventHandler(OnProcessIO(target_action=t,on_stdout=on_io,on_stderr=on_io)))
    return nodes


def generate_launch_description():
    share=Path(get_package_share_directory('vlm_bridge'))
    root=os.environ.get('VLM_PROJECT_ROOT') or (share/'project_root.txt').read_text().strip()
    defaults={
        'role':('ipc','실행 장비: ipc / jetson / camera'),
        'camera_rotation':('180','camera: 카메라 장착 방향. 180(뒤집어 단 카메라) / 0(바로 단 카메라). '
                           '드라이버가 컬러·깊이·camera_info를 함께 돌림'),
        'project_root':(root,'기존 설정·로그·모델·가상환경이 있는 프로젝트 경로'),
        'config':('','설정 JSON 경로. 기본: project_root/config/ipc_vlm.json'),
        'peer':('','상대 장비 IPv4. 비우면 설정 파일 사용'),
        'domain_id':('','ROS domain. 비우면 환경변수 VLM_ROS_DOMAIN_ID, 없으면 설정 network.domain_id(61). AMR-01 31 / AMR-02 61'),
        'camera_prefix':(os.environ.get('VLM_CAMERA_PREFIX') or '','IPC camera_source ros: 카메라 토픽 앞머리. <앞머리>/color/image_raw·/depth/image_raw·/color/camera_info를 받음. '
                         '비우면 환경변수 VLM_CAMERA_PREFIX, 없으면 설정 camera.prefix(/camera). 주행 카메라 다리 노드는 /ai/camera'),
        'rmw':(os.environ.get('VLM_RMW') or 'fastrtps','ROS 통신(DDS): fastrtps / cyclonedds. 기본은 환경변수 VLM_RMW, 없으면 fastrtps. '
               '카메라·amr·VLM·Jetson이 모두 같아야 함'),
        'dds_whitelist':(os.environ.get('VLM_DDS_WHITELIST') or 'false','IPC·카메라: Fast DDS UDP를 상대 장비로 나가는 주소와 127.0.0.1로만 제한 true / 제한 없음 false. '
                         '기본은 환경변수 VLM_DDS_WHITELIST, 없으면 false. Jetson은 늘 제한'),
        'local_ip':('','Ethernet 로컬 IPv4. 비우면 상대 주소의 경로에서 선택'),
        'topic_prefix':('','토픽 접두사. 비우면 설정 파일 사용'),
        'device':('','IPC RGB 장치. 비우면 설정 파일 사용'),
        'headless':('false','IPC GUI 없이 실행'),
        'snapshot':('false','첫 유효 결과의 IPC 창 캡처'),
        'duration':('0','최대 실행 초. 0은 사용자가 종료할 때까지'),
        'output_dir':('','새 결과 폴더. 비우면 자동 생성'),
        'output_mode':('states','Jetson 출력: states / sentence / append_summary'),
        'camera_source':('','IPC 영상 입력: v4l2 / ros. 비우면 설정 파일 사용'),
        'detections_enable':('false','IPC: amr /amr/vision/detections를 영상과 묶어 Jetson으로 전송(camera_source ros 필요)'),
        'depth_enable':('false','IPC: 정렬 깊이(compressedDepth)와 camera_info를 영상과 같은 stamp로 Jetson에 전송(camera_source ros 필요)'),
        'acs_url':('','IPC: 이벤트를 HTTP POST(JSON)로 넘길 ACS 주소(개발 ACS: http://192.168.0.177/api/acs/v1/vlm/events, '
                   '가짜 ACS: http://127.0.0.1:8080/events). 비우면 넘기지 않음'),
        'acs_manufacturer':('HANA_AI','IPC: ACS 기체 구분 제조사(모든 이벤트의 manufacturer)'),
        'acs_serial_number':('','IPC: ACS 기체 구분 번호(모든 이벤트의 serial_number). 리프트형 HA-AMR-001 / 컨베이어형 HA-AMR-002. '
                             'acs_url을 쓸 때 기체마다 지정'),
        'acs_schema':('flat','IPC: ACS로 보내는 이벤트 형식 flat(기본, 모든 kind가 같은 15개 키, 11/23 실제 ACS 저장 확인) / 2(통합 형식) / 1(통합 전 형식)'),
        'acs_token_file':('','IPC: ACS 인증 키 파일 경로(저장소 밖, 예 ~/.config/vlm/acs_token, chmod 600). 키 값이 아니라 경로만 준다. '
                          '비우면 환경변수 ACS_TOKEN, 그것도 없으면 인증 헤더 없이 보냄'),
        'translate_ko':('','IPC: 4B 문장 한국어 번역 노드(event_translator) true / false. 비우면 IPC에서 true(화면 4B 칸·이벤트 한국어). '
                        '켜면 ACS에는 한국어(*_ko)가 붙은 <prefix>/event_ko를 보냄'),
        'display_sync':('','IPC 화면: amr(amr 결과와 같은 촬영 시각 사진에 그 결과를 그림, 상자가 영상과 맞고 약 0.5초 늦음, 설정 기본) / latest(최신 사진에 가장 최근 결과). 비우면 설정 파일 사용'),
        'amr_box_mode':('','IPC: latest(최신 사진에 가장 최근 amr 박스를 붙여 바로 전송, 설정 기본) / paired(같은 시각 amr 박스 대기, 예전). 비우면 설정 파일 사용'),
        'block_trigger':(os.environ.get('VLM_BLOCK_TRIGGER') or '','IPC: 막힘 시작 신호 stop(제어 정지 완료 /amr/safety/*_stopped) / path_block(amr 막힘 판정 5초, 예전 방식: '
                         '노트북·재생 시험·정지 신호가 없는 기체). 기본은 환경변수 VLM_BLOCK_TRIGGER, 없으면 설정 ipc.block_trigger, 없으면 stop'),
        'record_enable':('false','IPC: 보낸 영상·깊이·amr 박스·바닥(1Hz)과 Jetson 물체 결과 전부를 결과 폴더 record/에 저장'),
        'registry_path':('','IPC: amr 등록 갤러리 폴더(예: ~/rag_test/gallery_dinov2_cam_clean). 바뀌면 사진 묶음을 Jetson 물체 노드로 전송'),
        'detections_source':('detections','Jetson: VLM 박스 정보 detections(amr 박스) / objects(Jetson 물체 노드 결과·등록 이름, objects_enable 필요)'),
        'objects_enable':('false','Jetson: 물체 노드(FastSAM+깊이 물체 나누기·등록 비교) 실행. IPC depth_enable·detections_enable 필요'),
        'objects_config':('','Jetson 물체 노드 설정 YAML. 비우면 project_root/config/jetson_objects.yaml'),
        'objects_source':('','깊이 물체를 만드는 곳(양쪽 같게): depth(Jetson이 깊이로 묶음, A2) / ipc(amr 후보·추적 번호, Jetson은 나누기·합치기·이름만, 11/11). 비우면 설정 파일 사용'),
        'category_once':('','Jetson vlm_path: 이름 없는 물체 분류를 추적 번호(o<n>)마다 기억 on(두 번 같으면 끝, 다르면 3번째로 다수결) / 매 프레임 off. jetson.launch.py 기본 on. objects_source ipc일 때만 번호가 이어짐'),
        'situation_enable':('false','Jetson: 큰 VLM(4B) 상황 판단 노드 실행. 일정 간격으로 사진 3장의 정상/이상을 <prefix>/situation으로 냄(objects_enable 권장)'),
        'thermal_enable':('true','Jetson: 온도·팬·전력을 2초마다 결과 폴더 thermal_<시각>/thermal.jsonl과 /diagnostics(jetson_thermal)로 기록'),
        'llm_enable':('false','Jetson: 상태 안내 LLM 노드(jetson_llm.py, amr_llm_msgs GenerateText 액션 /amr/llm/generate_text) 실행(12/09). 꺼져도 launch는 계속'),
        'llm_model':('','Jetson: LLM 모델 폴더. 비우면 ~/amr_status_llm/models/Qwen3-1.7B_int4_awq'),
        'llm_engines':('','Jetson: LLM 엔진 캐시. 비우면 ~/amr_status_llm/engines(0.26.0 서버가 만든 엔진)'),
        'llm_wait_ready':('true','Jetson: VLM 준비(MODEL_READY·SITUATION_READY) 뒤에 LLM 시작. false면 바로'),
        'situation_schedule':('','Jetson: 4B 묻는 방식 tick(정해진 간격 차례, 바쁘면 건너뜀) / continuous(앞 질문이 끝나면 바로 다음). 비우면 설정 jetson.situation_schedule 또는 tick'),
        'situation_interval':('','Jetson: 상황 판단 간격(초). 비우면 설정 jetson.situation_interval_s 또는 3'),
        'block_prompt':(os.environ.get('VLM_BLOCK_PROMPT') or '','Jetson: 4B 막힘 질문 글 scene(평소 질문과 같음, 지금 기본) / stop_fact(12/23 새 판: 맨 앞에 정지 사실'
                        '(IPC <prefix>/block_context, 정지 종류·앞/뒤·거리), 막힘 여부 대신 무엇을 하나·곧 비킬까·할 일, 번호 대신 이름) / stop_fact2(12/28 문장 다듬은 판: 로봇 정지 되풀이 금지·할 일 한 문장·물체 이름으로). '
                        '비우면 환경변수 VLM_BLOCK_PROMPT, 없으면 설정 jetson.situation_block_prompt, 없으면 scene'),
        'object_context':('off','Jetson: off / text (박스 정보를 문장으로 질의 앞에 넣음)'),
        'object_context_queries':('equipment','Jetson: text일 때 문장을 넣을 질의. people,equipment,path 중 쉼표 구분'),
        'query_set':('path512_v2','Jetson: path512_v2(기존 세 상태) / vlm_amr_v1(경로·바닥 위험·가까운 사람 위치) / '
                     'vlm_amr_v2(경로·경로 안 사람, amr 바닥 평면 사용) / vlm_path(detections_source objects일 때 이름 없는 물체 카테고리만, 경로 질문 없음). v1·v2는 IPC detections_enable:=true 필요'),
    }
    return LaunchDescription([DeclareLaunchArgument(name,default_value=default,description=desc)
                              for name,(default,desc) in defaults.items()]+[OpaqueFunction(function=start)])
