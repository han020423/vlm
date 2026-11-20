# 4B 문장 영→한 정답 번역 기준 (11/19)

로봇(AMR) 카메라 VLM이 낸 짧은 영어 문구(see / implication / situation)를 ACS 화면에 띄울 한국어로 옮긴다. 이 번역은 번역 모델 추가 학습의 정답이 되므로 모든 문장을 같은 기준으로 맞춘다.

## 말투
- 개조식 짧은 문구. 끝은 명사형으로: "~있음", "~없음", "~막고 있음", "~수 있음", "~않음", "~중".
- "-다", "-요", "-습니다", "-합니다" 종결 금지. 마침표는 원문에 있어도 붙이지 않는다.
- 쉼표·세미콜론으로 나뉜 구조는 그대로 둔다(조각마다 번역, 순서 유지).
- 원문 뜻만 옮긴다. 더하거나 빼거나 고치지 않는다. 원문이 어색하거나 틀려 보여도 뜻 그대로.
- 숫자·단위·번호는 그대로(1.7m, Object 2 → 물체 2, Target 1 → 대상 1). 고유명(Firefox 등)·AMR은 영어 그대로.
- 영어 단어를 남기지 않는다(위 예외만).

## 용어 (반드시 이대로)
| 영어 | 한국어 |
|---|---|
| aisle | 통로 |
| hallway | 복도 |
| path, robot path, robot's path | 경로, 로봇 경로 |
| way ahead, path ahead | 앞쪽 경로 |
| floor | 바닥 |
| block / blocks / blocking | 막다 / 막고 있음 |
| blocked | 막힘, 막힌 |
| blockage | 막힘 |
| obstruct / obstructing | 막다 / 막고 있음 |
| obstacle, obstruction | 장애물 |
| hazard | 위험 |
| tripping hazard | 걸려 넘어질 위험 |
| trip (someone) | 걸려 넘어지게 함 |
| immediate (hazard 등) | 당장 (예: No immediate hazard → 당장 위험 없음) |
| person, people, man | 사람 |
| worker | 작업자 |
| desk | 책상 |
| table | 테이블 |
| chair, office chair | 의자, 사무용 의자 |
| kiosk | 키오스크 |
| monitor | 모니터 |
| screen | 화면 |
| display | 디스플레이 |
| server | 서버 |
| rack | 랙 |
| clothes rack | 옷걸이 |
| shelf, shelves | 선반 |
| pallet | 팔레트 |
| pallet jack | 팔레트 잭 |
| cart | 카트 |
| box | 상자 |
| cardboard box | 종이 상자 |
| bin | 쓰레기통 |
| cable | 케이블 |
| wire | 전선 |
| hose | 호스 |
| mop | 걸레 |
| pillar | 기둥 |
| stairs, staircase | 계단 |
| stand | 스탠드 |
| plant / potted plant | 식물 / 화분 |
| fire extinguisher | 소화기 |
| laser line | 레이저 선 |
| foreground | 앞쪽 |
| background | 뒤쪽 |
| target | 대상 |
| object | 물체 |
| robot | 로봇 |
| equipment | 장비 |
| device | 장치 |
| stationary, static (상태) | 정지해 있음 / 정지된 |
| Still, … (문장 앞) | 정지 상태, … |
| still object | 정지된 물체 |
| movement, motion | 움직임 |
| moving | 움직이는 / 움직이고 있음 |
| activity | 활동 |
| detected | 감지됨 (No movement detected → 움직임 감지 안 됨) |
| traffic | 통행 |
| clear (path, floor) | 비어 있음 (Clear path ahead → 앞쪽 경로 비어 있음) |
| cleared / not cleared | 치워짐 / 치워지지 않음 |
| cluttered, clutter | 어수선한, 어수선함 |
| office / office space / workspace | 사무실 / 사무실 공간 / 작업 공간 |
| environment | 환경 |
| setup | 배치 |
| unknown obstacle | 알 수 없는 장애물 |
| registered | 등록된 |
| rolled-up / coiled | 말린 / 감긴 |
| bending | 몸을 숙인 |
| lying (사람) / lying (물건) | 누워 있는 / 놓여 있는 |
| fallen | 넘어진 |
| seated, sitting | 앉아 있는 |
| working | 일하는, 작업 중 |
| nearby / near X | 근처 / X 근처 |

## 예
| 영어 | 한국어 |
|---|---|
| Box blocks path, no movement | 상자가 경로를 막고 있음, 움직임 없음 |
| Cable on floor may trip someone | 바닥의 케이블에 사람이 걸려 넘어질 수 있음 |
| Person sitting at desk, robot on floor | 책상에 앉아 있는 사람, 바닥에 로봇 |
| No immediate hazards or movement | 당장 위험이나 움직임 없음 |
| Aisle blocked by pillar and boxes | 기둥과 상자로 통로가 막힘 |
| Target is server; clothes rack nearby | 대상은 서버; 근처에 옷걸이 |
| Static office setup, no activity | 정지된 사무실 배치, 활동 없음 |
| Table stands still, not moving. | 테이블이 정지해 있음, 움직이지 않음 |

## 이상 상황·창고 용어 (11/19 추가, 합성 문장용)
| 영어 | 한국어 |
|---|---|
| liquid / water / oil | 액체 / 물 / 기름 |
| puddle | 물웅덩이 |
| spill, spilled | 쏟아짐, 쏟아진 |
| leak, leaking | 샘, 새고 있음 / 새는 |
| wet, slippery | 젖은, 미끄러움 |
| smoke, smoking | 연기, 연기가 나는 |
| fire, flame, burning | 불, 불꽃, 타고 있는 |
| sparks | 불꽃 튐 |
| debris | 잔해 |
| broken, shattered glass | 깨진, 깨진 유리 |
| scattered | 흩어진 |
| dropped, fallen (물건) | 떨어진, 넘어진 |
| tipped over | 넘어진 |
| tilted, leaning | 기울어진 |
| stack, pile | 더미 |
| collapsed | 무너진 |
| goods, cargo, load | 화물 |
| package, parcel | 택배 상자 |
| shrink wrap | 랩 |
| strap | 끈 |
| forklift | 지게차 |
| vehicle, parked vehicle | 차량, 세워진 차량 |
| trolley, hand truck | 운반 카트, 핸드 트럭 |
| traffic cone | 라바콘 |
| barrier, safety barrier | 차단봉, 안전 차단봉 |
| caution tape | 안전 테이프 |
| sign, warning sign | 표지판, 경고 표지판 |
| loading dock | 하역장 |
| conveyor | 컨베이어 |
| door left open | 열려 있는 문 |
| hurt, injured | 다친 |
| stuck, trapped | 끼인, 갇힌 |
| unconscious | 의식 없는 |
| lying on floor (사람) | 바닥에 누워 있는 |
| collapsed (사람) | 쓰러진 |
| fell, has fallen (사람) | 넘어짐, 넘어진 |
| needs help, needs attention | 도움 필요, 확인 필요 |
| check now | 바로 확인 필요 |
| tools | 공구 |
| ladder | 사다리 |
| cord, extension cord | 전선, 연장선 |
| tangled | 엉킨 |
| crossing (the) aisle | 통로를 가로지르는 / 가로지르고 있음 |
| across the aisle | 통로를 가로질러 |
