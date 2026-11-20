"""추적 번호별 등록 이름 정하기. 프레임마다 따로 정하면 기준값 근처에서 이름이 깜빡여서, 최근 비교 점수를 모아 정한다.

- 붙이기: 최근 window번 중 need번 이상 같은 이름이 1위이면서 threshold 이상이고, 평균 점수 1·2위 차가 margin 이상.
- 지우기: 붙은 이름의 평균 점수가 clear 미만(붙이는 기준보다 낮게 두어 깜빡임을 막는다).
- 바꾸기: 다른 이름이 최근 switch번 연속 1위이면서 threshold 이상.
- 비교하지 않은 프레임(가까운 max_compare개 밖)은 forget_s 동안 마지막 이름을 유지한다.
ROS 없음. scores는 {이름: 유사도} 전체(갤러리 물체 모두).
"""
from collections import deque

NEGATIVE_PREFIX = 'neg_'  # src/objects/core.py와 같음: 오답 등록 물체는 이름으로 정하지 않는다


class NameVote:
    def __init__(self, threshold=0.61, clear=0.56, window=3, need=2, switch=2, margin=0.03, forget_s=3.0):
        self.threshold, self.clear, self.window, self.need = threshold, clear, window, need
        self.switch, self.margin, self.forget_s = switch, margin, forget_s
        self.tracks = {}  # 번호 → dict(history, name, score, seen)

    @staticmethod
    def top(scores):
        return max(scores, key=scores.get)

    def update(self, key, scores, t):
        """이번 비교 점수를 넣고 (이름 또는 None, 점수)를 돌려준다. 점수는 이름이 있으면 그 이름의 평균, 없으면 이번 1위 점수."""
        track = self.tracks.setdefault(key, dict(history=deque(maxlen=self.window), name=None, score=0.0, seen=t))
        track['history'].append(dict(scores))
        track['seen'] = t
        history = list(track['history'])
        average = {n: sum(h.get(n, 0.0) for h in history) / len(history) for n in scores}
        ranked = sorted(average, key=average.get, reverse=True)
        best = ranked[0]
        second = average[ranked[1]] if len(ranked) > 1 else -1.0
        name = track['name']
        if name is None:
            hits = sum(1 for h in history if self.top(h) == best and h[best] >= self.threshold)
            if hits >= self.need and average[best] - second >= self.margin and not best.startswith(NEGATIVE_PREFIX):
                name = best
        elif average.get(name, -1.0) < self.clear:
            name = None
        elif best != name:
            last = history[-self.switch:]
            if len(last) == self.switch and all(self.top(h) == best and h[best] >= self.threshold for h in last):
                name = None if best.startswith(NEGATIVE_PREFIX) else best  # 오답이 연달아 1위면 이름을 내린다
        track['name'] = name
        track['score'] = average[name] if name else max(scores.values())
        return name, track['score']

    def held(self, key, t):
        """비교하지 않은 프레임: forget_s 안이면 (마지막 이름, 점수), 아니면 None."""
        track = self.tracks.get(key)
        if track and track['name'] and t - track['seen'] <= self.forget_s:
            return track['name'], track['score']
        return None

    def forget(self, t):
        for key in [k for k, v in self.tracks.items() if t - v['seen'] > self.forget_s]:
            del self.tracks[key]
