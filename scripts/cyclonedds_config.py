#!/usr/bin/env python3
"""CycloneDDS 설정 파일(CYCLONEDDS_URI)을 만든다(11/25). launch(rmw:=cyclonedds)와 터미널 환경(VLM_RMW=cyclonedds)이 함께 쓴다.

Fast DDS 프로필과 같은 뜻: 상대 장비와는 이더넷 주소 하나로, 같은 PC는 루프백으로, 멀티캐스트 없이 유니캐스트로.
ROS Jazzy의 CycloneDDS 0.10.5 · rmw_cyclonedds_cpp 2.2.x 소스로 확인한 것:
- 상대 주소(Peers)와 번호(ParticipantIndex auto, 최대 32)는 rmw가 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST와 ROS_STATIC_PEERS로 만든다
  (localhost + 상대 IP). Peers는 목록이라 여기에 또 쓰면 겹치므로 쓰지 않는다. rmw가 만든 설정 뒤에 이 파일이 붙어, 같은 값은 이 파일이 이긴다.
- 인터페이스를 둘(루프백·이더넷) 쓰면 루프백 주소는 같은 PC일 때만 쓰고 그때 루프백을 먼저 고른다(기본 우선순위 2 > 0).
- 공유 메모리(iceoryx)는 기본이 꺼짐이라 쓰지 않는다. iceoryx가 없는 빌드에서는 SharedMemory 항목 자체가 오류라 넣지 않는다.
- 다른 점: 수신 소켓은 모든 인터페이스에 열린다(Fast DDS interfaceWhiteList와 다름). 알리고 보내는 주소는 아래 둘뿐이다.
실행: cyclonedds_config.py <상대 IP> <XML 경로> [내 이더넷 IP]
"""
import ipaddress
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as E

NS = 'https://cdds.io/config'
LOOPBACK = '127.0.0.1'
# UDP 한 묶음: Fast DDS UDPv4 기본(65500 B)과 같게. 루프백(MTU 65536)에서는 쪼개지지 않고, 이더넷에서는 지금처럼 IP가 쪼갠다.
# FragmentSize(기본 1344 B)는 그대로 둔다: 한 묶음에 48조각이 들어가고, 잃으면 잃은 조각만 다시 보낸다.
MAX_MESSAGE = '65500B'
# 컬러 영상 한 장이 0.92 MB다. 최소값(min)은 주지 않는다: 커널 상한(net.core.rmem_max)이 작으면 min에서는 시작을 거부한다.
RECEIVE_BUFFER = '16MB'
SEND_BUFFER = '4MB'
# 기본 30초면 선을 뺐다 꽂았을 때 다시 찾는 데 30초가 걸린다. Fast DDS 기본 알림 간격(3초)과 같게.
SPDP_INTERVAL = '3s'


def local_address(peer, local_ip=''):
    """상대 장비로 나가는 이 장비의 IPv4. local_ip를 주면 그것."""
    if local_ip:
        return str(ipaddress.IPv4Address(local_ip))
    route = subprocess.check_output(['ip', '-4', 'route', 'get', peer], text=True).split()
    return str(ipaddress.IPv4Address(route[route.index('src') + 1]))


def build(address):
    """설정 XML. address: 상대 장비와 쓰는 이 장비의 IPv4(루프백이면 루프백만)."""
    address = str(ipaddress.IPv4Address(address))
    E.register_namespace('', NS)

    def child(parent, name, text=None, **attrs):
        item = E.SubElement(parent, '{' + NS + '}' + name, attrs)
        item.text = text
        return item
    root = E.Element('{' + NS + '}CycloneDDS')
    domain = child(root, 'Domain', Id='any')
    general = child(domain, 'General')
    interfaces = child(general, 'Interfaces')
    child(interfaces, 'NetworkInterface', address=LOOPBACK)
    if address != LOOPBACK:  # 같은 인터페이스를 두 번 쓰면 시작하지 못한다
        # 이더넷 주소가 없어도(선을 뺌, 주소가 바뀜) 같은 PC 안 통신은 되게 한다
        child(interfaces, 'NetworkInterface', address=address, presence_required='false')
    child(general, 'AllowMulticast', 'false')
    child(general, 'MaxMessageSize', MAX_MESSAGE)
    child(child(domain, 'Discovery'), 'SPDPInterval', SPDP_INTERVAL)
    internal = child(domain, 'Internal')
    child(internal, 'SocketReceiveBufferSize', max=RECEIVE_BUFFER)
    child(internal, 'SocketSendBufferSize', max=SEND_BUFFER)
    return root


def uri(path):
    """CYCLONEDDS_URI 값. CycloneDDS는 file:// 뒤를 그대로 열므로(%XX를 풀지 않음) as_uri()를 쓰지 않는다. 쉼표는 설정 구분자다."""
    text = str(path)
    if ',' in text:
        raise ValueError(f'CycloneDDS 설정 경로에 쉼표를 쓸 수 없습니다: {text}')
    return 'file://' + text


def write(path, address):
    """설정 파일을 쓰고 CYCLONEDDS_URI 값을 돌려준다(쓰다 만 파일을 읽지 않게 바꿔치기)."""
    path = Path(path)
    value = uri(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    root = build(address)
    E.indent(root)
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    E.ElementTree(root).write(temporary, encoding='utf-8', xml_declaration=True)
    temporary.replace(path)
    return value


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (2, 3):
        print('사용법: cyclonedds_config.py <상대 IP> <XML 경로> [내 이더넷 IP]', file=sys.stderr)
        return 2
    peer = str(ipaddress.IPv4Address(args[0]))
    address = local_address(peer, args[2] if len(args) == 3 else '')
    write(args[1], address)
    print(f'ROS Jazzy domain={os.environ.get("ROS_DOMAIN_ID", "")} CycloneDDS interface={address} peer={peer}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
