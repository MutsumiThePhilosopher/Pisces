"""What reached the controller, what was acquired and what is still unknown.

Heartbeats are transport evidence, not scene observations or auditory events.
A delivery can be late and still account for a continuous capture interval.
A new stream may also overlap or leave an actually unobserved interval.
"""
from .perceptual_stream import measured_at

# AV sources send a heartbeat at least every two seconds. During silence an
# audio feature batch covers at most 64 * 80 ms. Allow two reporting periods.
VIDEO_REPORT = 2.
AUDIO_REPORT = 64*.08


class Freshness:
    def __init__(self):
        self.latest = self.boundary = self.delivery = None

    def accept(self,stream,packet,received):
        at = measured_at(packet)
        last = self.latest
        if last:
            elapsed = at-last["captured"]
            lag = float(received)/1.e6-at if received else None
            if stream!=last["stream"]:
                self.boundary = dict(before=last["captured"],after=at,
                                     interval=round(elapsed,4),earlier=last["stream"],later=stream)
            if lag is not None and lag>2*VIDEO_REPORT:
                # Never infer missing frames from a delayed delivery.
                if not self.delivery or self.delivery["end"]<last["captured"]:
                    self.delivery = dict(first=at,peak=lag,end=at)
                self.delivery["end"] = at
                self.delivery["peak"] = max(self.delivery["peak"],lag)
        self.latest = dict(stream=stream,captured=at,received=received,
                           closed=packet["terminal"],pixels=bool(packet["sha256"]),
                           monitor=packet["monitor"],seq=packet["seq"])

    def summary(self,now,audio):
        """Return distances to actual measurements. Timestamps are in seconds."""
        last = self.latest
        if not last:
            return dict(image="unseen",sound="unseen",live=False)
        age = now-last["captured"]
        received = last["received"]
        state = "sampled"
        if last["closed"]:
            state = "ended"
        elif not last["pixels"]:
            state = "missing"
        elif age < -2.:
            state = "clock"
        elif age>2*VIDEO_REPORT:
            state = ("delayed" if received and now-received/1.e6<=2*VIDEO_REPORT
                     else "no_update")
        sound = "sampled"
        if not last["monitor"]:
            sound = "no_monitor"
        elif audio is None:
            sound = "unseen"
        elif now-audio>2*AUDIO_REPORT:
            sound = "no_update"
        elif now-audio < -2.:
            sound = "clock"
        out = dict(image=state,sound=sound,live=state=="sampled",stream=last["stream"],
                   capture_age=round(age,3),sample=last["seq"],
                   arrival_age=round(now-received/1.e6,3) if received else None,
                   audio_age=round(now-audio,3) if audio is not None else None)
        if self.boundary:
            out["boundary"] = self.boundary
        if self.delivery:
            out["delayed_input"] = dict(end=self.delivery["end"],peak_s=round(self.delivery["peak"],3))
        return out


def current(eye,percepts,when):
    # A speech recognizer's silence is not a measurement of the source.
    source = eye.stream
    latest = max((rows[-1][1]["captured"] for k,rows in percepts.ranges.items()
                  if source and k.startswith(source+"/") and rows),default=None)
    return eye.freshness.summary(when/1.e6,latest)


def issues(status):
    return (status["image"] if not status["live"] else "",
            status["sound"] if status["sound"]!="sampled" else "")


def describe(status,transition=False):
    warning = {}
    if not status["live"]:
        warning["画面"] = {"ended":"本次采集已结束","no_update":"暂未收到新帧，现场状态未知",
            "missing":"最近一次采样没有画面","delayed":"积压的旧帧正在送到",
            "clock":"两端时间待核对","unseen":"尚未收到现场画面"}[status["image"]]
        if status.get("capture_age") is not None:
            warning.update(最近一帧距今秒=status["capture_age"],收到它距今秒=status["arrival_age"])
    if status["sound"]!="sampled":
        warning["声音"] = {"no_monitor":"本轮未取得回环信号","unseen":"还没有这一段音频的测量",
                          "no_update":"近期声音采样未到","clock":"声音时钟待核对"}[status["sound"]]
        if status.get("audio_age") is not None:
            warning["最后一段声音采样距今秒"] = status["audio_age"]
    if transition:
        boundary = status.get("boundary")
        lag = status.get("delayed_input")
        if status["live"] and status["sound"]=="sampled":
            warning["目前"] = "视听采样已到达"
        if boundary:
            warning["上次切换采集源两帧间隔秒_负值为重叠"] = boundary["interval"]
        if lag:
            warning["最近积压最大延迟秒_不等同于漏采"] = lag["peak_s"]
    return warning
