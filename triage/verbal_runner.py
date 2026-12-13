"""Verbal test in a background thread, around the verbal pipeline in verbal/ (its code is used unchanged).

Per casualty, ALWAYS `attempts` (2) passes, pipelined (teleops 2026-10-18):
    speak the verbal prompt -> record `record_s` from the Pico 8-mic array (a countdown on the console)
    -> the take goes to a processing thread (the verbal chain: WPE/gate/GSC/MVDR/SepFormer/Whisper/LFM) and the NEXT pass is
    prompted + recorded at the same time, so the mics never wait for the GPU.
The speaker / microphones are released (gate_open) right after the LAST recording: the motor test starts
then, while the takes are still being processed. The kept result: the best take - NORMAL, then ABNORMAL, then
ABSENT / NOT TESTABLE (2026-11-05, the user); a tie keeps the earlier take (so take 2 replaces take 1 only when it is
better: take 1 ABNORMAL + take 2 ABSENT = take 1). A take after a NORMAL one is not processed at all.

teleops 2026-10-21, the casualty flow (CASUALTY_FLOW_PLAN.md): ONE take per call, when it is the verbal's turn on the
speaker - open() -> take(1) -> [take(2, cancel=normal)] -> close(). Each take is processed in the background as
before; `normal` is set the moment a processed take is NORMAL, and a take 2 started before that is stopped there
(its prompt cut, its Pico capture stopped: pico_driver.CANCEL). start() / _run() above it stay the old order
(teleops --verbal-first).

teleops 2026-10-24, the microphone before EVERY take (_mic, a chain with the fallback: verbal_nulling's rode.py): the
Pico 8-mic array on USB -> the array and the whole chain; else the RØDE VideoMic GO II -> its take (mono) goes to
audioPipe.process_rode_take (VAD -> Whisper -> triage, no beams); both -> the array; neither -> SERIOUS ERROR (the take
is not recorded). Said once, and again whenever the microphone changes.

Test mode (no speaker / no microphones): wavs=[take1.wav, take2.wav] are used instead of the Pico, and the prompt
and the recording are simulated by waiting their real durations, so the timeline is the live one. A mono wav is a
RØDE take (the fallback's processing)."""
import contextlib
import json
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

try:
    import timings                                   # teleops: each sub-task's time in the run's TIMINGS
except ImportError:
    timings = None

VERBAL_NORMAL = "NORMAL"
VERBAL_RANK = {VERBAL_NORMAL: 0, "ABNORMAL": 1}         # the kept take: the lowest rank; anything else (ABSENT /
                                                        # NOT TESTABLE, an error) = 2. A tie: the earlier take


def _timer(step):
    """teleops: audio / <step> into the run's TIMINGS (timings.py); nothing elsewhere."""
    return timings.timer("audio", step) if timings is not None else contextlib.nullcontext()


def _casualty_name(path):
    """The casualty folder's name above `path` (<casualty>/raw/verbal since 2026-10-21; <casualty>/verbal before)."""
    p = Path(path)
    return next((q.name for q in [p] + list(p.parents) if q.name.startswith("casualty_")), p.parent.name)


def _to_run_folder(out):
    """teleops 2026-10-22 (the user: the processed verbal data in the same recordings folder as the trauma, motor
    and ocular files): the casualty's verbal files (out = <casualty>/raw/verbal) also in this run's folder,
    data/recordings/<run>/verbal/<casualty>/ (attempt_<n>/ stage wavs, transcript, triage, LLM answer;
    verbal.json, triage.json) - hard links, so no extra space; a copy where a link can't be made. recording.wav
    is left out: the raw take is there already as NN_<casualty>_audio_take<n>.wav. Called after every take and
    at the end; only in a run that has a folder (TELEOPS_RUN_DIR: the launcher's runs)."""
    if not os.environ.get("TELEOPS_RUN_DIR"):
        return
    try:
        import run_store
        src = Path(out)
        try:                         # the container mounts ~/teleops/data twice (/data and /opt/teleops/data):
            alt = Path(run_store.HERE) / "data" / src.relative_to("/data")      # a hard link can't cross the
            if alt.is_dir() and os.path.samefile(alt, src):                     # two, so link from the same
                src = alt                                                        # mount as the run folder
        except (ValueError, OSError):
            pass
        dst = Path(run_store.folder()) / "verbal" / run_store.casualty_name(_casualty_name(out))   # casualty_225825
        for f in sorted(src.rglob("*")):
            if not f.is_file() or f.name == "recording.wav":
                continue
            d = dst / f.relative_to(src)
            if d.exists():
                if os.path.samefile(f, d):
                    continue
                d.unlink()                                   # a copy of an older version: replaced
            d.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(f, d)
            except OSError:
                shutil.copy2(f, d)
    except Exception:
        pass                                                 # never stops the verbal task


RODE_RESPEAK_S = 1.0   # teleops 2026-11-05: a Pico take that failed later than this after its prompt ended -> the RØDE
                       # retry says the prompt once more first (the answer went unrecorded); sooner: it records at once
PICO_LEAD_S = 0.8   # teleops 2026-11-04 (the user): the Pico array starts this long before the prompt ENDS - its
                    # start-up (~0.8-1.1 s: port, raw REPL, soft reset, stream, the dropped 0.5 s burst) overlaps the
                    # prompt's end, so the kept audio begins about as the prompt ends (it was ~1 s after it)


class _Early:
    """Take n's Pico recording, started PICO_LEAD_S before the prompt ends (the casualty flow, the Pico array only).
    record_start (the mark, the take's camera frame, the "Listening" countdown) comes from the Pico driver: when the
    KEPT audio begins (pico_driver.ON_STREAM) - never before the prompt has ended (prompt_over), so the flow sees
    prompt_end, then record_start, as before."""

    def __init__(self, runner, n, cancel, mark, prompt_s):
        self.r, self.n, self.mark = runner, n, mark
        self.stop, self.prompt_over = threading.Event(), threading.Event()
        self.cancel = _Either(cancel, self.stop)
        self.got = self.exc = self.t_kept = None
        self.t_go = time.monotonic() + max(0.0, float(prompt_s) - PICO_LEAD_S)
        self.th = threading.Thread(target=self._run, daemon=True, name=f"verbal-record-{n}")
        self.th.start()

    def _run(self):
        try:
            while time.monotonic() < self.t_go:                  # until PICO_LEAD_S before the prompt's end
                if self.cancel.is_set():
                    return
                time.sleep(0.01)
            with _timer("record (Pico)"):
                self.got = self.r._record(self.n, self.cancel, on_stream=self._on_stream)
        except BaseException as e:                               # SystemExit too: re-raised by result()
            self.exc = e

    def _on_stream(self, t_kept, start_countdown):
        """From the Pico driver's read loop: return at once; the mark waits in its own thread."""
        def at():
            while not (self.prompt_over.is_set() and time.monotonic() >= t_kept):
                if self.cancel.is_set():
                    return
                time.sleep(0.005)
            self.t_kept = t_kept
            self.mark("record_start", f"verbal_record_{self.n}_start")
            self.r._grab_frame(self.n)
            start_countdown()
        threading.Thread(target=at, daemon=True, name=f"verbal-record-start-{self.n}").start()

    def abort(self):
        """The prompt was stopped or failed: the recording stops too (or never starts)."""
        self.stop.set()
        self.th.join(30)

    def result(self):
        """The prompt has ended: wait for the recording -> (x, sr, src) / None (stopped); its error re-raised."""
        self.prompt_over.set()
        self.th.join()
        if self.exc is not None:
            raise self.exc
        return self.got


class _Either:
    """Set when any of the events is (the countdown's stop: a failed OR a cancelled take)."""

    def __init__(self, *events):
        self.events = [e for e in events if e is not None]

    def is_set(self):
        return any(e.is_set() for e in self.events)

    def wait(self, timeout=None):
        end = None if timeout is None else time.monotonic() + timeout
        while not self.is_set():
            left = None if end is None else end - time.monotonic()
            if left is not None and left <= 0:
                return False
            time.sleep(0.02 if left is None else min(0.02, left))
        return True


class Verbal:
    def __init__(self, cfg, log=print):
        self.cfg = cfg
        self.log = log
        d = Path(cfg["dir"]).expanduser().resolve()
        if cfg.get("device") and cfg["device"] != "auto":
            os.environ["PIPELINE_DEVICE"] = cfg["device"]           # read by pipeline_v1_standalone/config.py
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
        t0 = time.time()
        import audioPipe                                            # noqa: E402  (the verbal pipeline)
        import audio_io
        import mic_array
        self.ap, self.audio_io, self.mic = audioPipe, audio_io, mic_array
        self.models = audioPipe._load_models()
        self.prompt_text = cfg.get("prompt_text") or audioPipe.AMBULATORY_PROMPT
        self.log(f"verbal models loaded in {time.time() - t0:.1f} s on {audioPipe.DEVICE}")

    # ------------------------------------------------------------------ one casualty
    def _reset(self, out_dir, t0, speaker, wavs, face_fn, frame_fn=None):
        """A new casualty's state (start() / open()). frame_fn() -> the newest upright camera frame (BGR) or None:
        the chain's own picture of each take, grabbed as its recording starts (teleops 2026-10-23, verbal_nulling)."""
        self.frame_fn, self.frames, self.frame_done = frame_fn, {}, {}
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.t0, self.speaker, self.wavs = t0, speaker, list(wavs or [])
        self.t0_wall = time.time() - (time.monotonic() - t0)   # t0 on the wall clock (the ICD report's time_ago)
        self.face_fn, self.faces = face_fn, {}
        self.gate_open = threading.Event()
        self.done = threading.Event()
        self.normal = threading.Event()                  # a processed take is NORMAL (no more takes needed)
        self.processed = {}                              # take n -> Event: its result is in (or it was skipped)
        self.marks = {}                                  # event name -> time.monotonic() (the casualty flow)
        self.result, self.attempts, self.events, self.error = None, [], [], None

    def start(self, out_dir, t0, speaker=True, wavs=None, face_fn=None, frame_fn=None):
        """Run the verbal test in a thread.  t0 = time.monotonic() of the casualty start (shared timeline).
        face_fn(take) -> the face's pixel (x, y) or None: called before every take (recorded with the take)."""
        self._reset(out_dir, t0, speaker, wavs, face_fn, frame_fn)
        self.th = threading.Thread(target=self._run, name="verbal", daemon=True)
        self.th.start()

    def ev(self, name):
        self.marks[name] = time.monotonic()
        t = self.marks[name] - self.t0
        self.events.append((name, round(t, 2)))
        self.log(f"[verbal {t:6.2f}s] {name}")

    def _speak(self, attempt):
        a = self.ap
        if self.speaker:
            try:                                                 # 2026-11-05: 'Recording completed.' may still
                import speaker                                   # play on its own (speaker.playing) - after it
                speaker.wait_quiet()
            except ImportError:
                pass
            a.speak_prompt(self.prompt_text, a.PROMPT_AUDIO, a.PROMPT_FLAG)     # blocks until playback ends
        else:                                                    # simulate: wait for the prompt's real length
            import soundfile
            info = soundfile.info(str(a.PROMPT_AUDIO))
            time.sleep(info.frames / info.samplerate)

    def _speak_turn(self, cancel=None):
        """The casualty flow: speak the prompt (speak_prompt's steps, with a player that can be stopped). -> False:
        cancelled while it played (cut). No speaker: printed only, at once (as _speak with no speaker, utils
        _prompt_setup)."""
        if not self.speaker:
            return not (cancel is not None and cancel.is_set())
        import subprocess
        import audio_player
        a = self.ap
        a.clear_flag(a.PROMPT_FLAG)
        wav = a.ensure_prompt_audio(self.prompt_text, a.PROMPT_AUDIO, meta_path=a.PROMPT_META)
        player = audio_player.find_audio_player()
        if not player:
            raise RuntimeError("No supported audio player found on system (tried paplay, aplay, mpv, ffplay)")
        try:                                                     # teleops 2026-11-04: the speaker card chosen again
            import speaker                                       # and its volume 100% (speaker.py) - the casualty
            speaker.refresh()                                    # flow's verbal prompt did not do it
        except ImportError:
            pass
        cmd = {"paplay": ["paplay", str(wav)], "aplay": ["aplay", "-q", str(wav)],
               "mpv": ["mpv", "--no-video", "--really-quiet", str(wav)],
               "ffplay": ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(wav)]}.get(player, [player, str(wav)])
        t = time.time()
        proc = subprocess.Popen(cmd)
        while proc.poll() is None:
            if cancel is not None and cancel.is_set():
                proc.terminate()
                proc.wait(timeout=2)
                return False
            time.sleep(0.02)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
        a.set_completion_flag(flag_path=a.PROMPT_FLAG, prompt_text=self.prompt_text, duration_sec=time.time() - t,
                              extra_metadata={"audio_file": str(wav)})
        return True

    def _mic(self):
        """The take's microphone (teleops 2026-10-24): ("array", None) the Pico 8-mic array | ("rode", its ALSA device)
        the RØDE fallback, only when the array is not on USB. Neither: SERIOUS ERROR (raised: the take is not
        recorded). A chain without the fallback: the Pico, as always. Said when it is new or changes."""
        rode = getattr(self.ap, "rode", None)
        if rode is None:
            return "array", None
        kind, dev = rode.choose()
        if kind is None:
            self._mic_said = None
            raise SystemExit(rode.NO_MIC)
        if kind != getattr(self, "_mic_said", None):
            self._mic_said = kind
            self.log("[audio] Microphone: the Pico 8-mic array" if kind == "array" else
                     f"[audio] !! Microphone: {rode.NAME} - the FALLBACK, the Pico 8-mic array is not on USB "
                     "(one mic: no beamforming, no direction gate)")
        return kind, dev

    def _record(self, attempt, cancel=None, on_stream=None, use=None):
        """-> (x, sr, src), or None when cancel was set while it recorded (the casualty flow: take 2 stopped).
        The RØDE (src "rode"): x is mono at 16 kHz, the take as the mic gave it is attempt_<n>/recording.wav.
        on_stream(t_kept, start_countdown) (teleops 2026-11-04, _Early): the Pico's stream has started, its kept
        audio begins at t_kept - the countdown starts when on_stream says so, not here.
        use=(kind, device) (teleops 2026-11-05, _rode_retry): this microphone, not the usual choice."""
        sec = int(self.cfg["record_s"])
        mic = dev = None
        self._take_mic = None
        if use is not None:
            mic, dev = use
        elif not self.wavs:
            mic, dev = self._mic()                               # the Pico array, else the RØDE, else SERIOUS ERROR
        self._take_mic = mic
        done, failed = threading.Event(), threading.Event()
        stopped = _Either(failed, cancel)

        def start_countdown():
            try:                                                 # the console countdown (teleops countdown.py):
                import countdown                                 # its last line waits for the real end; a
                countdown.start(sec, "Listening", tag="audio", stop=stopped, until=done,     # failure ends it at once
                                end_text=f"Recorded (attempt {attempt})",
                                stopped_text=lambda: (f"Recording FAILED (attempt {attempt})" if failed.is_set() else
                                                      f"Recording stopped (attempt {attempt}): an earlier take is "
                                                      "NORMAL"))
            except ImportError:
                pass
        if on_stream is None:
            start_countdown()
        try:
            if self.wavs:
                f = self.wavs[min(attempt - 1, len(self.wavs) - 1)]
                rode = getattr(self.ap, "rode", None)
                if rode is not None and __import__("soundfile").info(str(f)).channels == 1:
                    x, self.rode_sr = rode.load(f)               # a mono wav: a RØDE take (-> 16 kHz)
                    sr = 16000
                else:
                    x, sr = self.audio_io.load(f)
                if cancel is not None:                           # simulate the recording time
                    if cancel.wait(sec):
                        return None
                else:
                    time.sleep(sec)
                src = str(f)
            else:
                try:                                             # <run>/NN_<casualty>_audio_take<n>.wav
                    import run_store
                    rec = run_store.reserve("wav", f"audio_take{attempt}",
                                            "audio (WPE/gate/SepFormer/Whisper/LFM)" if mic == "array" else
                                            "audio (RØDE fallback mic: VAD/Whisper/LFM)", _casualty_name(self.out))
                except ImportError:
                    rec = None
                if mic == "rode":
                    rode = self.ap.rode
                    adir = self.out / f"attempt_{attempt}"
                    adir.mkdir(parents=True, exist_ok=True)
                    path = adir / "recording.wav"                # the take as the mic gave it (48 kHz, 24-bit)
                    if not rode.record(path, sec, dev, cancel):
                        return None                              # stopped on purpose (an earlier take is NORMAL)
                    x, mic_sr = rode.load(path)
                    self.rode_sr = mic_sr
                    if rec:
                        try:
                            os.link(path, rec)
                        except OSError:
                            shutil.copy2(path, rec)
                    return x, 16000, "rode"
                import pico_driver                               # the chain's own (audio_io imports it from there)
                pico_driver.CANCEL = cancel
                pico_driver.ON_STREAM = (lambda t: on_stream(t, start_countdown)) if on_stream is not None else None
                try:
                    x, sr = self.audio_io.record(sec)
                except KeyboardInterrupt:
                    if cancel is not None and cancel.is_set():
                        return None                              # stopped on purpose (the Pico was told to stop)
                    raise
                finally:
                    pico_driver.CANCEL = None
                    pico_driver.ON_STREAM = None
                src = "pico"
                if rec:
                    self.audio_io.save_recording(rec, x, sr)
            return x, sr, src
        except BaseException:
            failed.set()
            raise
        finally:
            done.set()

    def _channels(self, x):
        """Configured mics minus any silent (dead / unplugged) channel - a silent mic makes WPE singular."""
        ignore = set(self.cfg.get("ignore") or [])
        dead = []
        if self.cfg.get("auto_drop_dead_mics", True):
            peak = x.abs().max(dim=1).values
            dead = [i for i in range(x.shape[0]) if float(peak[i]) == 0.0 and i not in ignore]
        ch = self.mic.active_channels(sorted(ignore | set(dead)))
        return ch, self.mic.reference_index(ch), dead

    def _process(self, x, sr, adir, face=None, frame=None):
        import torch
        if x.dim() == 1:                                 # a RØDE take (the fallback mic, mono at 16 kHz)
            with torch.no_grad():
                triage, text = self.ap.process_rode_take(x, adir, self.models, mic_sr=getattr(self, "rode_sr", None))
            return triage, text, ["rode"], []
        ch, ref, dead = self._channels(x)
        if dead:
            self.log(f"[verbal] silent mic channel(s) {dead} left out")
        # teleops 2026-10-23 (verbal_nulling): the face check's pixel (YOLO, before the take) steers the chain's beams
        # and its gate window at the casualty - triage/config.yaml verbal.steer: face (default) | ahead; only for a
        # chain that takes it (TAKES_FACE); no face: the chain looks straight ahead
        kw = {}
        if face is not None and getattr(self.ap, "TAKES_FACE", False) and self.cfg.get("steer", "face") == "face":
            kw["face_xy"] = face
        if frame is not None and getattr(self.ap, "TAKES_FRAME", False) and self.cfg.get("steer", "face") == "face":
            kw["frame"] = frame                          # the take's own frame: the chain finds the face itself
        with torch.no_grad():
            triage, text = self.ap.process_take(x, sr, ch, ref, adir, self.models, **kw)   # (the audio model's own point)
        return triage, text, ch, dead

    def _grab_frame(self, n):
        """teleops 2026-10-23 (verbal_nulling): take n's own camera frame, grabbed in a thread as its recording starts
        (the Pico is never delayed); the chain finds the casualty's face in it, steers at it and saves it marked with the
        take. Nothing without frame_fn (no camera: the test mode)."""
        if self.frame_fn is None:
            return
        done = self.frame_done.setdefault(n, threading.Event())

        def grab():
            try:
                self.frames[n] = self.frame_fn()
            except Exception as e:
                self.log(f"[audio] !! own frame (take {n}) failed: {e}")
            finally:
                done.set()
        threading.Thread(target=grab, name=f"verbal-frame-{n}", daemon=True).start()

    def _frame_of(self, n):
        """Take n's own frame (waits a moment for its grab), or None."""
        done = self.frame_done.get(n)
        if done is not None:
            done.wait(3.0)
        return self.frames.pop(n, None)

    def _processed(self, n):
        return self.processed.setdefault(n, threading.Event())

    def _process_takes(self, jobs):
        """One take after the other, on the GPU (the processing thread of start() and open())."""
        while True:
            job = jobs.get()
            if job is None:
                return
            n, x, sr, src, adir = job
            if any(a["verbal_alertness"] == VERBAL_NORMAL for a in self.attempts):
                self.ev(f"verbal_result_{n}: not processed (an earlier take is NORMAL)")
                self.log(f"[audio] Attempt {n}: not needed (attempt 1 is NORMAL)")
                self._processed(n).set()
                continue
            try:
                t = time.time()
                if hasattr(self.models[2], "trace"):      # (a take the LLM never sees leaves no old steps)
                    self.models[2].trace = []
                with _timer("process take"):              # its stages / models: audioPipe, lfm_infer
                    triage, text, ch, dead = self._process(x, sr, adir, face=self.faces.get(n),
                                                           frame=self._frame_of(n))
                try:                                      # teleops: the LLM's input, answer and raw replies
                    (adir / "llm_answer.json").write_text(json.dumps(dict(
                        input_transcript=text, result=triage, steps=getattr(self.models[2], "trace", None) or []),
                        indent=1, ensure_ascii=False) + "\n")
                except Exception:
                    pass
                self.attempts.append(dict(attempt=n, source=src, verbal_alertness=triage.get("verbal_alertness"),
                                          triage=triage, transcript=text, mics=ch, silent_mics=dead,
                                          process_s=round(time.time() - t, 2), face_xy=self.faces.get(n)))
                self.ev(f"verbal_result_{n}: {triage.get('verbal_alertness')}")
                self.log(f'[audio] Transcript {n}: ' + (f'"{text}"' if text.strip() else "(nothing heard)"))
                v = triage.get("verbal_alertness")
                self.log(f'[audio] Attempt {n}: {v}')
                regs = triage.get("injury_regions")              # same rule as Audio_Thread.trauma_done():
                named = [r for r in regs if r not in ("No Region", "No Injury", "N/A", "")] \
                    if isinstance(regs, (list, tuple)) else []   # NORMAL + an injury named = done (2026-10-21)
                need = "needed - the DGX judges the frames"   # (2026-10-31: the 2nd angle only when unresponsive + lying)
                if os.environ.get("TELEOPS_TRAUMA_LINE") != "verdict":   # 2026-11-04: the casualty flow says it ONCE,
                    self.log("[audio] Trauma: " + (f"not needed (injuries described: {', '.join(named)})"  # after
                                                   if v == VERBAL_NORMAL and named else      # the verbal result
                                                   f"{need} (verbal NORMAL, but no injury described)"   # (Audio_Thread
                                                   if v == VERBAL_NORMAL else f"{need} (verbal {v})"))  # vision_due)
                # (the LLM's JSON answer is no longer printed - 2026-10-22, the user: status and predictions only;
                #  it is in attempt_<n>/triage.json and llm_answer.json)
                if v == VERBAL_NORMAL:
                    self.normal.set()                    # the casualty flow: a take 2 still running stops now
            except (Exception, SystemExit) as e:                 # SystemExit: the Pico / verbal code's errors
                self.error = f"{e!r}"
                self.log(f"[verbal] ERROR (attempt {n}): {str(e) or repr(e)}")
                (self.out / f"error_{n}.txt").write_text(traceback.format_exc())
            finally:
                _to_run_folder(self.out)                 # teleops 2026-10-22: also in data/recordings/<run>/verbal/
                self._processed(n).set()

    def _take_end(self, n):
        """When take n's recording ended, on the wall clock (the verbal observation: the ICD report's time_ago)."""
        rel = next((t for name, t in self.events if name in (f"verbal_record_{n}_end", f"verbal_record_{n}_stopped")),
                   None)
        return None if rel is None else round(self.t0_wall + rel, 3)

    def _finish(self):
        """The kept result (the best take: NORMAL, then ABNORMAL, then ABSENT / NOT TESTABLE; a tie = the earlier one;
        2026-11-05, the user) -> triage.json, verbal.json, self.summary; done."""
        self.attempts.sort(key=lambda a: a["attempt"])
        kept = min(self.attempts, key=lambda a: (VERBAL_RANK.get(a.get("verbal_alertness"), 2), a["attempt"]),
                   default=None)
        self.result = kept["triage"] if kept else None
        out = dict(result=self.result or dict(verbal_alertness="NOT_TESTABLE", injury_regions="N/A",
                                               injury_types="N/A"),
                   kept_attempt=kept["attempt"] if kept else None,
                   kept_at=self._take_end(kept["attempt"]) if kept else None,
                   attempts=self.attempts, prompt=self.prompt_text, events=self.events, error=self.error)
        (self.out / "triage.json").write_text(json.dumps(out["result"]) + "\n")
        (self.out / "verbal.json").write_text(json.dumps(out, indent=2) + "\n")
        _to_run_folder(self.out)                         # teleops 2026-10-22: also in data/recordings/<run>/verbal/
        self.summary = out
        self.done.set()

    def _before_take(self, n):
        """The casualty's face before take n (YOLO)."""
        if self.face_fn is not None:                    # the casualty's face before the take (YOLO)
            try:
                with _timer("face check"):
                    self.faces[n] = self.face_fn(n)
            except Exception as e:
                self.log(f"[audio] !! face check failed: {e}")

    def _run(self):
        import queue
        n_max = max(1, int(self.cfg["attempts"]))
        jobs = queue.Queue()
        worker = threading.Thread(target=self._process_takes, args=(jobs,), name="verbal-process", daemon=True)
        worker.start()
        try:
            for n in range(1, n_max + 1):
                adir = self.out / f"attempt_{n}"
                adir.mkdir(parents=True, exist_ok=True)
                self._before_take(n)
                self.ev(f"verbal_prompt_{n}_start")
                self.log(f'[audio] Prompt {n}: "{self.prompt_text}"')
                with _timer("prompt (speaker)"):
                    self._speak(n)
                self.ev(f"verbal_record_{n}_start")
                self._grab_frame(n)
                try:
                    with _timer("record (Pico)"):
                        x, sr, src = self._record(n)
                except (Exception, SystemExit) as e:             # 2026-11-05: a failed Pico take -> the RØDE, if there
                    x, sr, src = self._rode_retry(n, e, None, self.marks.get(f"verbal_record_{n}_start"),
                                                  speak=lambda: self._speak(n))
                self.ev(f"verbal_record_{n}_end")
                if src == "pico":
                    self.audio_io.save_recording(adir / "recording.wav", x, sr)
                if n == n_max:
                    self.gate_open.set()                         # no more prompts / recordings: motor may go now
                    self.ev("speaker_and_mics_free")
                jobs.put((n, x, sr, src, adir))                  # processed while the next pass is recorded
        except (Exception, SystemExit) as e:                     # pico_driver raises SystemExit: not silent
            self.error = f"{e!r}"
            self.log(f"[verbal] ERROR: {str(e) or repr(e)}")
            (self.out / "error.txt").write_text(traceback.format_exc())
        finally:
            if not self.gate_open.is_set():
                self.gate_open.set()
                self.ev("speaker_and_mics_free")
            jobs.put(None)
            worker.join()
            self._finish()

    # ------------------------------------------------------------------ teleops: the casualty flow, one take per call
    @property
    def n_max(self):
        return max(1, int(self.cfg["attempts"]))

    def open(self, out_dir, t0, speaker=True, wavs=None, face_fn=None, frame_fn=None):
        """A new casualty for the casualty flow: the processing thread starts; nothing is said or recorded yet."""
        import queue
        self._reset(out_dir, t0, speaker, wavs, face_fn, frame_fn)
        self.jobs = queue.Queue()
        self.worker = threading.Thread(target=self._process_takes, args=(self.jobs,), name="verbal-process",
                                       daemon=True)
        self.worker.start()

    def _rode_retry(self, n, err, cancel=None, t_prompt_end=None, speak=None, mark=None):
        """teleops 2026-11-05 (the user): a FAILED Pico take is recorded again with the RØDE when one is plugged in.
        err: the Pico take's error (re-raised when this was not a Pico take, the take was stopped on purpose, recorded
        wavs are used, or no RØDE is there). The prompt is said once more first when the failure came more than
        RODE_RESPEAK_S after it ended (speak(); False = cancelled while it played). mark(name, event): the casualty
        flow's record_start, if the Pico never got that far. -> (x, sr, src) | None (cancelled)."""
        rode = getattr(self.ap, "rode", None)
        if (self.wavs or rode is None or getattr(self, "_take_mic", None) != "array"
                or (cancel is not None and cancel.is_set())):
            raise err
        try:
            dev = rode.find_device()
        except Exception:
            dev = None
        if not dev:
            raise err
        late = t_prompt_end is not None and time.monotonic() - t_prompt_end > RODE_RESPEAK_S
        again = late and speak is not None
        self.log(f"[verbal] !! the Pico take failed ({str(err) or repr(err)}) - attempt {n} again with the "
                 f"{rode.NAME}" + (", after the prompt once more" if again else ""))
        self.ev(f"verbal_record_{n}_pico_failed")
        try:
            (self.out / f"pico_failed_{n}.txt").write_text(traceback.format_exc())
        except OSError:
            pass
        if again:
            self.ev(f"verbal_prompt_{n}_again_start")
            self.log(f'[audio] Prompt {n} again: "{self.prompt_text}"')
            with _timer("prompt (speaker)"):
                if speak() is False:
                    self.ev(f"verbal_prompt_{n}_again_stopped")
                    return None                                  # stopped on purpose meanwhile
            self.ev(f"verbal_prompt_{n}_again_end")
        if mark is not None and "record_start" not in self.marks_of(n):
            mark("record_start", f"verbal_record_{n}_start")     # the Pico never streamed: the take starts now
            self._grab_frame(n)
        with _timer("record (RØDE, after a failed Pico take)"):
            return self._record(n, cancel, use=("rode", dev))

    def _early_record(self, n, cancel, mark):
        """teleops 2026-11-04: an _Early recording for take n, or None (the old order: record after the prompt) - no
        speaker, recorded wavs (--verbal-wav), the RØDE fallback, or the prompt's length / the mic not known."""
        if not self.speaker or self.wavs:
            return None
        try:
            if self._mic()[0] != "array":
                return None
            a = self.ap
            wav = a.ensure_prompt_audio(self.prompt_text, a.PROMPT_AUDIO, meta_path=a.PROMPT_META)
            import soundfile
            info = soundfile.info(str(wav))
            prompt_s = info.frames / float(info.samplerate)
        except (Exception, SystemExit):                          # (no mic: the take says it, as before)
            return None
        return _Early(self, n, cancel, mark, prompt_s)

    def take(self, n, cancel=None, on_event=None):
        """Take n, NOW (the flow has waited for the verbal's turn): the face check, the prompt, the recording (at once
        when the prompt ends); then the take goes to the processing thread. cancel (an Event; take 2: `normal`): set
        before or while the prompt / the recording runs -> stopped there, nothing processed. on_event(name) at
        prompt_start / prompt_end / record_start / record_end. -> "recorded" | "cancelled" | "error"."""
        def mark(name, event):
            self.ev(event)
            if on_event is not None:
                on_event(name)
        try:
            adir = self.out / f"attempt_{n}"
            adir.mkdir(parents=True, exist_ok=True)
            self._before_take(n)
            if cancel is not None and cancel.is_set():
                self.ev(f"verbal_prompt_{n}_not_needed")
                self.log(f"[audio] Attempt {n}: not needed (attempt 1 is NORMAL)")
                return "cancelled"
            mark("prompt_start", f"verbal_prompt_{n}_start")
            self.log(f'[audio] Prompt {n}: "{self.prompt_text}"')
            early = self._early_record(n, cancel, mark)          # 2026-11-04: the Pico starts before the prompt ends
            try:
                with _timer("prompt (speaker)"):
                    spoke = self._speak_turn(cancel)
            except BaseException:
                if early is not None:
                    early.abort()
                raise
            if not spoke:
                if early is not None:
                    early.abort()
                mark("prompt_end", f"verbal_prompt_{n}_stopped")
                self.log(f"[audio] Attempt {n}: not needed (attempt 1 is NORMAL) - prompt {n} stopped")
                return "cancelled"
            mark("prompt_end", f"verbal_prompt_{n}_end")
            try:
                if early is None:
                    mark("record_start", f"verbal_record_{n}_start")
                    self._grab_frame(n)
                    with _timer("record (Pico)"):
                        got = self._record(n, cancel)
                else:
                    got = early.result()                         # record_start was marked by the stream
            except (Exception, SystemExit) as e:                 # 2026-11-05: a failed Pico take -> the RØDE, if there
                got = self._rode_retry(n, e, cancel, self.marks.get(f"verbal_prompt_{n}_end"),
                                       speak=lambda: self._speak_turn(cancel), mark=mark)
            mark("record_end", f"verbal_record_{n}_end" if got is not None else f"verbal_record_{n}_stopped")
            if got is None:
                self.log(f"[audio] Attempt {n}: not needed (attempt 1 is NORMAL) - take {n} stopped")
                return "cancelled"
            x, sr, src = got
            if src == "pico":
                self.audio_io.save_recording(adir / "recording.wav", x, sr)
            self._processed(n)
            self.jobs.put((n, x, sr, src, adir))         # processed in the background
            return "recorded"
        except (Exception, SystemExit) as e:             # pico_driver raises SystemExit: not silent
            self.error = f"{e!r}"
            msg = str(e) or repr(e)
            self.log(f"[verbal] {msg}" if msg.startswith("SERIOUS ERROR") else f"[verbal] ERROR (attempt {n}): {msg}")
            (self.out / f"error_{n}.txt").write_text(traceback.format_exc())
            if on_event is not None and "prompt_end" not in self.marks_of(n):
                on_event("prompt_end")
            return "error"

    def marks_of(self, n):
        """The flow's names of take n's events so far (prompt_start, ...)."""
        names = {f"verbal_prompt_{n}_start": "prompt_start", f"verbal_prompt_{n}_end": "prompt_end",
                 f"verbal_prompt_{n}_stopped": "prompt_end", f"verbal_record_{n}_start": "record_start",
                 f"verbal_record_{n}_end": "record_end", f"verbal_record_{n}_stopped": "record_end"}
        return {names[k] for k in self.marks if k in names}

    def known(self, n):
        """Is take n's result in (or was it skipped / not recorded)?"""
        e = self.processed.get(n)
        return e is None or e.is_set()

    def close(self):
        """No more takes: waits for the processing of the recorded ones -> the result (self.summary); done is set."""
        self.gate_open.set()
        self.jobs.put(None)
        self.worker.join()
        self._finish()
        return self.summary
