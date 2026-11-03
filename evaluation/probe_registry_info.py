"""<prefix>/registry_info(latched)와 jetson_objects 진단을 잠시 받아 출력한다(갤러리 전달 확인용)."""
import json
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from diagnostic_msgs.msg import DiagnosticArray
from std_msgs.msg import String

prefix = sys.argv[1] if len(sys.argv) > 1 else '/vlm_live'
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
rclpy.init()
node = Node('probe_registry_info')
out = {}
node.create_subscription(String, prefix + '/registry_info', lambda m: out.__setitem__('info', json.loads(m.data)),
                         QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
node.create_subscription(DiagnosticArray, '/diagnostics', lambda m: out.__setitem__(
    'diag', {kv.key: kv.value for s in m.status if s.name == 'jetson_objects' for kv in s.values}), 10)
end = time.monotonic() + seconds
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.1)
print(json.dumps(out, ensure_ascii=False))
node.destroy_node()
rclpy.shutdown()
