#!/usr/bin/env python3
"""Standalone shoulder-dominant gait for the calibrated SpotMicro.
Bench-test with body supported. Servo directions are inferred from prior calibration.
"""
import signal
import time
import math
import json
from pathlib import Path
from adafruit_servokit import ServoKit

# PCA9685: knee, shoulder, hip for each leg
FR = (0, 1, 2)
RR = (3, 4, 5)
RL = (6, 7, 8)
FL = (9, 10, 11)
GROUPS = ((FR, RL), (FL, RR))
CENTER = [90, 110, 90, 100, 80, 90, 100, 80, 80, 100, 90, 90]
DIRECTION = [1]*6 + [-1]*6
# +1 logical shoulder motion should move foot toward nose.
# Change individual entries only after supported bench testing.
SHOULDER_SIGN = {FR: 1, RR: 1, RL: 1, FL: 1}
KNEE_SIGN = {FR: 1, RR: 1, RL: 1, FL: 1}
FORWARD_SIGN = 1
SHOULDER_SWING = 16.0  # +/- degrees, 32 degrees total
KNEE_LIFT = 12.0
MAX_OFFSET = 20.0
DT = 0.02
DEFAULT_SPEED = 40
DEFAULT_CYCLES = 4


NAMES = [f'{leg} {joint}' for leg in ('Front Right','Rear Right','Rear Left','Front Left') for joint in ('Knee','Shoulder','Hip')]
CONFIRMED = set()
CAL_MIN, CAL_MAX = 0, 180
FILE = Path(__file__).resolve().with_name('servo_calibration.json')


def load():
    global CENTER, DIRECTION, CONFIRMED
    if not FILE.exists():
        print('No calibration file. Using base centers and directions. Use K to calibrate.')
        return
    try:
        data = json.loads(FILE.read_text())
        a, d = data['center'], data['direction']
        c = data.get('confirmed', list(range(12))) # legacy saved file
        if not all(isinstance(items, list) for items in (a, d, c)) or len(a)!=12 or len(d)!=12 or not all(type(x) in (int,float) and CAL_MIN<=x<=CAL_MAX for x in a) or not all(type(x)==int and x in (-1,1) for x in d) or not all(type(x)==int and 0<=x<12 for x in c):
            raise ValueError('Invalid calibration')
        CENTER, DIRECTION, CONFIRMED = a, d, set(c)
        print(f'Loaded calibration: {len(CONFIRMED)}/12 channels')
    except (OSError, ValueError, KeyError, TypeError) as e:
        print('Cannot load calibration:', e)


def save(ch, angle, direction):
    global CENTER, DIRECTION, CONFIRMED
    a, d, c = CENTER.copy(), DIRECTION.copy(), CONFIRMED | {ch}
    a[ch], d[ch] = angle, direction
    temp = FILE.with_suffix('.tmp')
    temp.write_text(json.dumps({'center':a,'direction':d,'confirmed':sorted(c)}, indent=4))
    temp.replace(FILE)
    CENTER, DIRECTION, CONFIRMED = a, d, c
    print(f'Saved channel {ch}: {angle} degrees, direction {direction:+d}')


POSE_FILE = FILE.with_name('spotmicro_poses.json')
# Positive logical hip motion is assumed to move a foot outward.
HIP_OUT_SIGN = {FR: 1, RR: 1, RL: 1, FL: 1}
HIP_SWING = 16.0  # Side-step hip amplitude about the standing pose.
SIDE_KNEE_LIFT = 16.0
TURN_SWING = 18.0  # Shoulder amplitude around the standing angle.
TURN_HIP_SWING = 6.0
TURN_KNEE_LIFT = 14.0


def poses_from_disk():
    poses = {}
    for name in ('rest', 'sit'):
        pose = CENTER.copy()
        for leg in (FR, RR, RL, FL):
            k, s, _ = leg
            folded = name == 'rest' or leg in (RR, RL)
            pose[k] = clamp(k, CENTER[k] + DIRECTION[k]*KNEE_SIGN[leg]*(18 if folded else 2))
            pose[s] = clamp(s, CENTER[s] - DIRECTION[s]*SHOULDER_SIGN[leg]*(14 if folded else 2))
        poses[name] = pose
    if POSE_FILE.exists():
        data = json.loads(POSE_FILE.read_text())
        for name in poses:
            angles = data[name]
            if not isinstance(angles, list) or len(angles) != 12 or not all(
                type(v) in (int, float) and 0 <= v <= 180 for v in angles
            ):
                raise ValueError(f'Invalid {name} calibration in {POSE_FILE}')
            poses[name] = angles
    else:
        print('Using estimated rest and sit angles. Support the body for first setup.')
    return poses


def calibrate(robot):
    choices = {'1': 'stand', '2': 'sit', '3': 'rest'}
    while True:
        choice = input('Calibrate 1 stand, 2 sit, 3 folded rest, Q exit: ').strip().lower()
        if choice == 'q':
            return
        if choice not in choices:
            continue
        name = choices[choice]
        pose = CENTER if name == 'stand' else robot.poses[name]
        robot.transition(pose)
        while True:
            for ch, label in enumerate(NAMES):
                print(f'{ch:2d} {label:22} {pose[ch]:6.1f} deg   dir {DIRECTION[ch]:+d}')
            entry = input('Channel and angle, e.g. 4 85; or 4 R to reverse standing direction; Q back: ').split()
            if len(entry) == 1 and entry[0].lower() == 'q':
                break
            try:
                ch_text, value = entry
                ch = int(ch_text)
                if not 0 <= ch < 12:
                    raise ValueError
                reverse = value.lower() == 'r'
                if reverse and name != 'stand':
                    raise ValueError
                angle = pose[ch] if reverse else float(value)
                if not 0 <= angle <= 180:
                    raise ValueError
            except ValueError:
                print('Enter a channel 0-11 and an angle 0-180. R is available in stand calibration.')
                continue
            candidate = pose.copy()
            candidate[ch] = angle
            robot.transition(candidate)
            try:
                if name == 'stand':
                    save(ch, angle, -DIRECTION[ch] if reverse else DIRECTION[ch])
                    pose = CENTER
                else:
                    updated = dict(robot.poses, **{name: candidate})
                    temp = POSE_FILE.with_suffix('.tmp')
                    temp.write_text(json.dumps(updated, indent=2))
                    temp.replace(POSE_FILE)
                    robot.poses = updated
                    pose = candidate
                    print(f'Saved {name} channel {ch} at {angle:g} degrees')
            except OSError as error:
                print('Save failed:', error)
                robot.transition(pose)
        robot.transition(CENTER)


def clamp(ch, angle):
    return max(0.0, CENTER[ch]-MAX_OFFSET,
               min(180.0, CENTER[ch]+MAX_OFFSET, angle))


class MotionStopped(Exception):
    """Leave the active gait at a complete servo frame."""


class SpotMicro:
    def __init__(self):
        self.stop_requested = False
        self.kit = ServoKit(channels=16, address=0x40, frequency=50)
        for ch in range(12):
            # Same pulse convention as the preceding controller.
            self.kit.servo[ch].set_pulse_width_range(1000, 2000)
        self.poses = poses_from_disk()
        self.current = self.poses['rest'].copy()

    def power_on(self):
        self.write(self.current, absolute=True)
        time.sleep(0.35)
        self.transition(CENTER, minimum=3.0)

    def release(self):
        for ch in range(12):
            self.kit.servo[ch].angle = None

    def transition(self, target, minimum=0.35):
        distance = max(abs(a-b) for a,b in zip(self.current, target))
        if distance:
            self.move(target, max(minimum, distance / 18), absolute=True)

    def write(self, pose, absolute=False):
        target = list(pose) if absolute else [clamp(ch, a) for ch, a in enumerate(pose)]
        for ch, angle in enumerate(target):
            self.kit.servo[ch].angle = angle
        self.current = target

    def move(self, target, duration, absolute=False):
        start = self.current.copy()
        steps = max(1, math.ceil(duration / DT))
        begin = time.monotonic()
        for i in range(1, steps+1):
            if self.stop_requested:
                raise MotionStopped
            t = i / steps
            ease = t*t*(3-2*t)
            self.write([a+(b-a)*ease for a,b in zip(start,target)], absolute=absolute)
            time.sleep(max(0, begin+duration*t-time.monotonic()))

    def joint(self, pose, leg, knee=None, shoulder=None):
        k, s, h = leg
        if knee is not None:
            pose[k] = clamp(k, CENTER[k]+DIRECTION[k]*KNEE_SIGN[leg]*knee)
        if shoulder is not None:
            pose[s] = clamp(s, CENTER[s]+DIRECTION[s]*SHOULDER_SIGN[leg]*shoulder)
        pose[h] = CENTER[h]

    def stand(self):
        # Replant one foot at a time so three feet can support the body.
        for leg in (FR, RL, FL, RR):
            knee, shoulder, hip = leg
            if all(self.current[ch] == CENTER[ch] for ch in leg):
                continue
            pose = self.current.copy()
            if any(pose[ch] != CENTER[ch] for ch in (shoulder, hip)):
                pose[knee] = clamp(knee, CENTER[knee] + DIRECTION[knee]*KNEE_SIGN[leg]*KNEE_LIFT)
                self.move(pose, 0.18)
                pose[shoulder], pose[hip] = CENTER[shoulder], CENTER[hip]
                self.move(pose, 0.24)
            pose[knee] = CENTER[knee]
            self.move(pose, 0.20)
        self.write(CENTER)
        time.sleep(0.25)

    def half_step(self, swing, support, sign, duration, knee_lift=KNEE_LIFT):
        # 1. Lift swing legs first; support shoulders remain still.
        pose = self.current.copy()
        for leg in swing:
            self.joint(pose, leg, knee=knee_lift)
        self.move(pose, duration*0.23)

        # 2. Swing lifted legs toward travel direction, push support legs opposite.
        pose = self.current.copy()
        for leg in swing:
            self.joint(pose, leg, shoulder=sign*SHOULDER_SWING)
        for leg in support:
            self.joint(pose, leg, knee=0, shoulder=-sign*SHOULDER_SWING)
        self.move(pose, duration*0.54)

        # 3. Lower swing feet before exchanging the two groups.
        pose = self.current.copy()
        for leg in swing:
            self.joint(pose, leg, knee=0)
        self.move(pose, duration*0.23)

    def walk(self, direction, speed=DEFAULT_SPEED, cycles=DEFAULT_CYCLES):
        if direction not in (-1, 1):
            raise ValueError('direction must be +1 or -1')
        speed = max(0, min(100, int(speed)))
        if speed == 0:
            self.stand()
            return
        knee_lift = KNEE_LIFT + 2.0 if direction == 1 else KNEE_LIFT
        sign = direction*FORWARD_SIGN
        duration = 1.25 - 0.70*(speed/100.0)  # duration per half-step
        self.transition(CENTER)
        for _ in range(max(1, int(cycles))):
            self.half_step(GROUPS[0], GROUPS[1], sign, duration, knee_lift)
            self.half_step(GROUPS[1], GROUPS[0], sign, duration, knee_lift)
        self.stand()

    def lateral_or_turn(self, mode, sign, speed, cycles):
        self.transition(CENTER)
        if speed == 0:
            return
        duration = 1.00 - 0.48 * speed / 100
        lift = SIDE_KNEE_LIFT if mode == 'side' else TURN_KNEE_LIFT
        for _ in range(cycles):
            for swing, support in (GROUPS, GROUPS[::-1]):
                pose = self.current.copy()
                for leg in swing:
                    self.joint(pose, leg, knee=lift)
                    # Keep the hip at its previous position during lift.
                    pose[leg[2]] = self.current[leg[2]]
                self.move(pose, duration * 0.23)
                for leg in (*swing, *support):
                    _, shoulder, hip = leg
                    side = 1 if leg in (FL, RL) else -1
                    phase = sign if leg in swing else -sign
                    if mode == 'side':
                        pose[hip] = CENTER[hip] + phase*side*DIRECTION[hip]*HIP_OUT_SIGN[leg]*HIP_SWING
                    else:
                        # Left yaw sends right swing feet forward and left swing feet back.
                        pose[shoulder] = CENTER[shoulder] - phase*side*DIRECTION[shoulder]*SHOULDER_SIGN[leg]*FORWARD_SIGN*TURN_SWING
                        # For left yaw the front feet swing left and rear feet right.
                        end = 1 if leg in (FL, FR) else -1
                        pose[hip] = CENTER[hip] + phase*side*end*DIRECTION[hip]*HIP_OUT_SIGN[leg]*TURN_HIP_SWING
                self.move(pose, duration * 0.54)
                for knee, _, _ in swing:
                    pose[knee] = CENTER[knee]
                self.move(pose, duration * 0.23)
        self.stand()

    def run_motion(self, cmd, speed, cycles):
        def request_stop(signum, frame):
            self.stop_requested = True

        previous = signal.signal(signal.SIGINT, request_stop)
        try:
            print('Moving. Press Ctrl+C to stop and stand.', flush=True)
            # A stop during the rise from sit should complete the rise directly.
            rising_to_stand = True
            self.transition(CENTER)
            rising_to_stand = False
            if cmd == 'F':
                self.forward(speed, cycles)
            elif cmd == 'B':
                self.backward(speed, cycles)
            else:
                mode = 'side' if cmd in ('L', 'R') else 'turn'
                sign = 1 if cmd in ('L', 'TL') else -1
                self.lateral_or_turn(mode, sign, speed, cycles)
        except MotionStopped:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            self.stop_requested = False
            print('Stopping and returning to stand.', flush=True)
            if rising_to_stand:
                self.transition(CENTER)
            else:
                # Plant any lifted feet before re-centering one leg at a time.
                planted = self.current.copy()
                for knee, _, _ in (FR, RR, RL, FL):
                    planted[knee] = CENTER[knee]
                if planted != self.current:
                    self.move(planted, 0.24)
                self.stand()
        finally:
            signal.signal(signal.SIGINT, previous)
            self.stop_requested = False

    def forward(self, speed=DEFAULT_SPEED, cycles=DEFAULT_CYCLES):
        self.walk(1, speed, cycles)

    def backward(self, speed=DEFAULT_SPEED, cycles=DEFAULT_CYCLES):
        self.walk(-1, speed, cycles)


def main():
    print('Support the robot with all feet clear; keep hands away from joints.')
    load()
    robot = SpotMicro()
    speed = DEFAULT_SPEED
    cycles = DEFAULT_CYCLES
    try:
        robot.power_on()
        while True:
            print(f'\nF Forward | B Backward | S Stand | V Speed ({speed}) | C Cycles ({cycles}) | K Calibrate | Q Quit')
            print('D Sit | L/R Step left/right | TL/TR Turn left/right | Q Fold and release')
            cmd = input('Command: ').strip().upper()
            if cmd in ('F', 'B', 'L', 'R', 'TL', 'TR'):
                robot.run_motion(cmd, speed, cycles)
            elif cmd == 'S':
                robot.transition(CENTER)
            elif cmd == 'D':
                robot.transition(robot.poses['sit'])
            elif cmd == 'V':
                try:
                    speed = max(0, min(100, int(input('Speed 0-100: '))))
                except ValueError:
                    print('Enter a whole number.')
            elif cmd == 'C':
                try:
                    cycles = max(1, min(20, int(input('Cycles 1-20: '))))
                except ValueError:
                    print('Enter a whole number.')
            elif cmd == 'K':
                calibrate(robot)
            elif cmd == 'Q':
                robot.transition(robot.poses['rest'], minimum=3.0)
                break
            else:
                print('Unknown command.')
    except (KeyboardInterrupt, EOFError):
        print('\nStopping.')
    finally:
        robot.release()
        print('Servo signals released.')


if __name__ == '__main__':
    main()
