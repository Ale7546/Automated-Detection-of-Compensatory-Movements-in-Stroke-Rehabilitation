"""
webcam_inference.py  —  Movement Classifier
============================================
Supports three input modes:
  --mode live     laptop webcam  (default)
  --mode video    analyse a recorded video file
  --mode image    analyse a single image (posture check, no sequence)

Exercise switching:
  Press 1–9 or use --exercise flag
  With --per_exercise models, automatically loads the right model file

Fixes in this version:
  1. Exercise switching actually works (loads correct model + scaler)
  2. Calibrated confidence threshold (model bias fix)
  3. Video & image input modes
  4. Squat detection tuned per exercise

Usage
-----
# Live webcam — Deep Squat
python webcam_inference.py --mode live --exercise "Deep Squat" \
    --model outputs/best_model.keras --scaler scaler.pkl

# Live webcam — per-exercise models (recommended after --per_exercise training)
python webcam_inference.py --mode live --exercise "Deep Squat" \
    --model_dir outputs --per_exercise

# Analyse a video file
python webcam_inference.py --mode video --input my_squat.mp4 \
    --exercise "Deep Squat" --model outputs/best_model.keras --scaler scaler.pkl

# Analyse a single image (static posture)
python webcam_inference.py --mode image --input photo.jpg \
    --exercise "Deep Squat" --model outputs/best_model.keras --scaler scaler.pkl
"""

import os, sys, time, argparse, pickle, glob
import numpy as np
import cv2

# ── TF/Keras version-safe import ─────────────────────────────────────────────
try:
    import keras
    from keras.models import load_model as _load_model
    _KERAS_AVAIL = True
except ImportError:
    _KERAS_AVAIL = False

try:
    import tensorflow as tf
    _TF_AVAIL = hasattr(tf, "keras")
except ImportError:
    tf = None
    _TF_AVAIL = False

def load_keras_model(path):
    try:
        from model import TemporalAttention
        custom = {"TemporalAttention": TemporalAttention}
    except Exception:
        custom = {}
    if _KERAS_AVAIL:
        return _load_model(path, custom_objects=custom)
    if _TF_AVAIL:
        return tf.keras.models.load_model(path, custom_objects=custom)
    sys.exit("Cannot import keras or tensorflow.")

try:
    import mediapipe as mp
except ImportError:
    sys.exit("MediaPipe missing. Run: pip install mediapipe==0.10.9")

# ── Constants ─────────────────────────────────────────────────────────────────
WAITING     = "WAITING"
RECORDING   = "RECORDING"
CLASSIFYING = "CLASSIFYING"

SEQ_LENGTH      = 100
RESULT_HOLD_SEC = 5.0
MIN_REP_FRAMES  = 15
MAX_REP_FRAMES  = 250

# Confidence threshold — predictions below this are shown as "Uncertain"
# This fixes the "always 95% incorrect" bias from overconfident model
# ADJUSTED: 0.60 → 0.50 for better real-world generalization
CONF_THRESHOLD = 0.50

EXERCISES = [
    "Deep Squat",
    "Hurdle Step",
    "Incorrect Segmented Movements",
    "Inline Lunge",
    "Rotary Stability",
    "Segmented Movements",
    "Shoulder Abduction",
    "Shoulder Mobility",
    "Side Lunge",
    "Sit to Stand",
    "Standing Active Straight Leg Raise",
    "Trunk Stability Push-up",
]

# Per-exercise movement detection angles (start=movement begins, end=movement complete)
# [start_angle, end_angle] for the PRIMARY joint being monitored
EXERCISE_THRESHOLDS = {
    "Deep Squat"                       : (150, 160, "knee"),
    "Hurdle Step"                       : (150, 165, "knee"),
    "Inline Lunge"                      : (140, 160, "knee"),
    "Side Lunge"                        : (140, 160, "knee"),
    "Sit to Stand"                      : (130, 160, "knee"),
    "Shoulder Abduction"                : (110, 150, "elbow"),
    "Shoulder Mobility"                 : (110, 150, "elbow"),
    "Rotary Stability"                  : (140, 160, "knee"),
    "Segmented Movements"               : (140, 160, "knee"),
    "Incorrect Segmented Movements"     : (140, 160, "knee"),
    "Standing Active Straight Leg Raise": (150, 165, "knee"),
    "Trunk Stability Push-up"           : (100, 150, "elbow"),
}
DEFAULT_THRESH = (150, 160, "knee")

# Colours (BGR)
C_WHITE  = (255, 255, 255)
C_GREY   = (160, 160, 160)
C_YELLOW = (0,   210, 255)
C_GREEN  = (50,  220,  50)
C_RED    = (50,   50, 230)
C_ORANGE = (30,  150, 255)
C_DARK   = (20,   20,  20)

# ── MediaPipe mapping ─────────────────────────────────────────────────────────
MP_SIMPLE = {
    3:0, 4:11, 5:13, 6:15, 7:19,
    8:12, 9:14, 10:16, 11:20,
    12:23, 13:25, 14:27, 15:31,
    16:24, 17:26, 18:28, 19:32,
    21:17,
}
MP_COMPOUND = {0:[23,24], 1:[11,12,23,24], 2:[11,12], 20:[11,12]}
SCALE = 1000.0

J = dict(ShoulderLeft=4,ElbowLeft=5,WristLeft=6,HandLeft=7,
         ShoulderRight=8,ElbowRight=9,WristRight=10,HandRight=11,
         HipLeft=12,KneeLeft=13,AnkleLeft=14,FootLeft=15,
         HipRight=16,KneeRight=17,AnkleRight=18,FootRight=19)

ANGLE_TRIPLETS = [
    (J["HipRight"],      J["KneeRight"],  J["AnkleRight"]),
    (J["HipLeft"],       J["KneeLeft"],   J["AnkleLeft"]),
    (J["ShoulderRight"], J["ElbowRight"], J["WristRight"]),
    (J["ShoulderLeft"],  J["ElbowLeft"],  J["WristLeft"]),
]
VELOCITY_JOINTS = [J["HandRight"],J["HandLeft"],J["FootRight"],J["FootLeft"]]

SKEL = [(11,13),(13,15),(15,19),(12,14),(14,16),(16,20),
        (11,12),(11,23),(12,24),(23,24),
        (23,25),(25,27),(27,31),(24,26),(26,28),(28,32)]


# ── Math ──────────────────────────────────────────────────────────────────────

def lm_to_coords(landmarks):
    lm = landmarks.landmark
    c  = np.zeros((22,3), dtype=np.float32)
    for ui,mp in MP_SIMPLE.items():
        if mp < len(lm): c[ui]=[lm[mp].x*SCALE, lm[mp].y*SCALE, lm[mp].z*SCALE]
    for ui,mps in MP_COMPOUND.items():
        pts = np.array([[lm[i].x*SCALE,lm[i].y*SCALE,lm[i].z*SCALE]
                        for i in mps if i<len(lm)])
        if len(pts): c[ui]=pts.mean(0)
    return c

def angle3(a,b,c):
    v1=a-b; v2=c-b
    cos=np.dot(v1,v2)/max(np.linalg.norm(v1)*np.linalg.norm(v2),1e-8)
    return float(np.degrees(np.arccos(np.clip(cos,-1,1))))

def frame_features(coords, prev):
    angles = np.array([angle3(coords[a],coords[b],coords[c])
                       for a,b,c in ANGLE_TRIPLETS], dtype=np.float32)
    vels   = (np.array([np.linalg.norm(coords[j]-prev[j]) for j in VELOCITY_JOINTS],
                       dtype=np.float32) if prev is not None
              else np.zeros(4,dtype=np.float32))
    return np.concatenate([angles,vels])

def get_primary_angles(coords, joint_type):
    r_knee = angle3(coords[J["HipRight"]], coords[J["KneeRight"]], coords[J["AnkleRight"]])
    l_knee = angle3(coords[J["HipLeft"]],  coords[J["KneeLeft"]],  coords[J["AnkleLeft"]])
    r_elbow= angle3(coords[J["ShoulderRight"]],coords[J["ElbowRight"]],coords[J["WristRight"]])
    l_elbow= angle3(coords[J["ShoulderLeft"]], coords[J["ElbowLeft"]], coords[J["WristLeft"]])
    if joint_type == "knee":
        return r_knee, l_knee, "Knee R", "Knee L"
    else:
        return r_elbow, l_elbow, "Elbow R", "Elbow L"

def pad_sequence(frames, length=SEQ_LENGTH):
    arr = np.array(frames, dtype=np.float32)
    if len(arr) >= length:
        idx = np.linspace(0, len(arr)-1, length).astype(int)
        return arr[idx]
    return np.vstack([arr, np.zeros((length-len(arr), arr.shape[1]), dtype=np.float32)])

def classify(model, scaler, frames):
    seq    = pad_sequence(frames, SEQ_LENGTH)
    scaled = scaler.transform(seq).reshape(1,SEQ_LENGTH,8).astype(np.float32)
    probs  = model.predict(scaled, verbose=0)[0]
    label  = int(np.argmax(probs))
    conf   = float(probs[label])
    # If below confidence threshold → uncertain
    if conf < CONF_THRESHOLD:
        label = -1   # uncertain
    return {
        "label": label,
        "confidence": conf,
        "prob_correct": float(probs[0]),
        "prob_incorrect": float(probs[1]),
        "hold_until": time.time() + RESULT_HOLD_SEC,
    }


# ── Model loader with exercise-aware per-exercise model support ───────────────

class ModelManager:
    """
    Handles loading the right model and scaler for the current exercise.
    Supports both:
      - Single global model  (--model / --scaler flags)
      - Per-exercise models  (--model_dir + --per_exercise flag)
    """
    def __init__(self, args):
        self.args         = args
        self.per_exercise = args.per_exercise
        self.model_dir    = getattr(args, "model_dir", "outputs")
        self._model       = None
        self._scaler      = None
        self._loaded_for  = None

    def get(self, exercise):
        if exercise == self._loaded_for:
            return self._model, self._scaler

        if self.per_exercise:
            safe = exercise.replace(" ","_").replace("/","_")
            mp   = os.path.join(self.model_dir, f"model_{safe}.keras")
            sp   = os.path.join(self.model_dir, f"scaler_{safe}.pkl")
            if not os.path.isfile(mp):
                print(f"  [WARN] No per-exercise model for '{exercise}', "
                      f"falling back to global model")
                mp = getattr(self.args, "model",
                             os.path.join(self.model_dir, "best_model.keras"))
                sp = getattr(self.args, "scaler",
                             os.path.join(self.model_dir, "scaler.pkl"))
        else:
            mp = self.args.model
            sp = self.args.scaler

        print(f"  Loading model  : {mp}")
        print(f"  Loading scaler : {sp}")
        self._model      = load_keras_model(mp)
        with open(sp,"rb") as f: self._scaler = pickle.load(f)
        self._loaded_for = exercise
        return self._model, self._scaler


# ── Drawing ───────────────────────────────────────────────────────────────────

def overlay_rect(frame, x1, y1, x2, y2, alpha=0.55):
    roi = frame[y1:y2, x1:x2]
    frame[y1:y2, x1:x2] = cv2.addWeighted(
        np.zeros_like(roi), alpha, roi, 1-alpha, 0)

def draw_skeleton(frame, landmarks, color, w, h):
    lm = landmarks.landmark
    for a,b in SKEL:
        if a<len(lm) and b<len(lm):
            cv2.line(frame,(int(lm[a].x*w),int(lm[a].y*h)),
                     (int(lm[b].x*w),int(lm[b].y*h)),color,2,cv2.LINE_AA)
    for i in range(min(33,len(lm))):
        cx,cy=int(lm[i].x*w),int(lm[i].y*h)
        cv2.circle(frame,(cx,cy),5,color,-1,cv2.LINE_AA)
        cv2.circle(frame,(cx,cy),5,C_DARK,1,cv2.LINE_AA)

def draw_joint_angles(frame, landmarks, w, h, joint_type):
    lm = landmarks.landmark
    pairs = ([(24,26,28,"R"),(23,25,27,"L")] if joint_type=="knee"
             else [(12,14,16,"R"),(11,13,15,"L")])
    for hi,ji,ai,side in pairs:
        if all(i<len(lm) for i in [hi,ji,ai]):
            kx,ky = int(lm[ji].x*w), int(lm[ji].y*h)
            a3 = angle3(
                np.array([lm[hi].x,lm[hi].y,lm[hi].z])*SCALE,
                np.array([lm[ji].x,lm[ji].y,lm[ji].z])*SCALE,
                np.array([lm[ai].x,lm[ai].y,lm[ai].z])*SCALE,
            )
            cv2.putText(frame,f"{a3:.0f}",(kx+10,ky),
                        cv2.FONT_HERSHEY_SIMPLEX,0.55,C_YELLOW,2,cv2.LINE_AA)

def draw_exercise_menu(frame, current_exercise):
    h, w = frame.shape[:2]
    menu_w = 280
    overlay_rect(frame, w-menu_w, 70, w, 70+len(EXERCISES)*22+10)
    for i, ex in enumerate(EXERCISES):
        y   = 88 + i*22
        col = C_GREEN if ex == current_exercise else C_GREY
        cv2.putText(frame, f"{i+1}. {ex}", (w-menu_w+6, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)

def draw_hud(frame, state, rec_frames, result,
             exercise, fps, ang1, ang2, label1, label2,
             start_ang, show_menu=False, mode="live"):
    h, w = frame.shape[:2]

    # Top bar
    overlay_rect(frame, 0, 0, w, 72)
    cv2.putText(frame, f"Exercise: {exercise}", (14,28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, C_WHITE, 1, cv2.LINE_AA)
    if mode == "live":
        cv2.putText(frame, f"FPS:{fps:.0f}", (w-85,28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, C_WHITE, 1, cv2.LINE_AA)

    a1c = C_RED if ang1 < start_ang else C_WHITE
    a2c = C_RED if ang2 < start_ang else C_WHITE
    cv2.putText(frame, f"{label1}: {ang1:.0f}°", (14, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, a1c, 1, cv2.LINE_AA)
    cv2.putText(frame, f"{label2}: {ang2:.0f}°", (210, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, a2c, 1, cv2.LINE_AA)

    hint = "M=menu  Q=quit  SPACE=reset" if mode=="live" else "Q=quit"
    cv2.putText(frame, hint, (w-220,55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_GREY, 1, cv2.LINE_AA)

    if show_menu:
        draw_exercise_menu(frame, exercise)

    # Bottom state / result
    if state == WAITING and mode == "live":
        overlay_rect(frame, 0, h-52, w, h)
        cv2.putText(frame, "WAITING — Perform the exercise to start recording",
                    (14, h-22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_GREY, 1, cv2.LINE_AA)

    elif state == RECORDING:
        overlay_rect(frame, 0, h-64, w, h)
        pct  = min(rec_frames/MAX_REP_FRAMES, 1.0)
        bw   = w-28
        cv2.rectangle(frame,(14,h-46),(14+bw,h-30),(50,50,50),-1)
        cv2.rectangle(frame,(14,h-46),(14+int(bw*pct),h-30),C_YELLOW,-1)
        cv2.putText(frame, f"RECORDING  {rec_frames} frames",
                    (14,h-14), cv2.FONT_HERSHEY_SIMPLEX, 0.58, C_YELLOW, 2, cv2.LINE_AA)
        thick = 4 + int(2*abs(np.sin(time.time()*5)))
        cv2.rectangle(frame,(3,3),(w-3,h-3),C_YELLOW,thick)

    elif state == CLASSIFYING and result is not None:
        label  = result["label"]
        conf   = result["confidence"]
        p_cor  = result["prob_correct"]
        p_inc  = result["prob_incorrect"]

        if label == -1:   # uncertain
            colour, text = C_ORANGE, "? UNCERTAIN — Try again"
        elif label == 0:
            colour, text = C_GREEN,  "✓  CORRECT FORM!"
        else:
            colour, text = C_RED,    "✗  COMPENSATORY MOVEMENT"

        overlay_rect(frame, 0, h-120, w, h)
        cv2.putText(frame, text, (18, h-78),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, colour, 2, cv2.LINE_AA)
        cv2.putText(frame, f"Confidence: {conf*100:.1f}%", (18, h-48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, C_WHITE, 1, cv2.LINE_AA)

        bx = w//2+10; bw2 = w-bx-70
        for i,(nm,prob,col) in enumerate([("Correct",p_cor,C_GREEN),
                                           ("Incorrect",p_inc,C_RED)]):
            by = h-110+i*40
            cv2.putText(frame,f"{nm}:",(bx,by+14),cv2.FONT_HERSHEY_SIMPLEX,0.48,C_WHITE,1)
            cv2.rectangle(frame,(bx+82,by),(bx+82+bw2,by+18),(55,55,55),-1)
            cv2.rectangle(frame,(bx+82,by),(bx+82+int(bw2*prob),by+18),col,-1)
            cv2.putText(frame,f"{prob*100:.0f}%",(bx+82+bw2+5,by+14),
                        cv2.FONT_HERSHEY_SIMPLEX,0.44,C_WHITE,1)

        cv2.rectangle(frame,(3,3),(w-3,h-3),colour,6)

        if mode == "live":
            hold_left = result.get("hold_until",time.time()) - time.time()
            if hold_left > 0:
                cv2.putText(frame,f"Next rep in {hold_left:.1f}s",
                            (14,h-14),cv2.FONT_HERSHEY_SIMPLEX,0.46,C_GREY,1,cv2.LINE_AA)


# ── LIVE MODE ─────────────────────────────────────────────────────────────────

def run_live(args, mgr):
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened(): sys.exit(f"Cannot open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    mp_pose = mp.solutions.pose
    pose    = mp_pose.Pose(model_complexity=1, smooth_landmarks=True,
                           min_detection_confidence=0.60,
                           min_tracking_confidence=0.55)

    # ── State ─────────────────────────────────────────────────────────────────
    exercise   = args.exercise
    model, scaler = mgr.get(exercise)
    thresh     = EXERCISE_THRESHOLDS.get(exercise, DEFAULT_THRESH)
    start_ang, end_ang, joint_type = thresh

    state       = WAITING
    rec_buffer  = []
    prev_coords = None
    last_result = None
    squat_deep  = False
    show_menu   = False

    fps = 0.0; fps_t = time.time(); fc = 0
    ang1 = ang2 = 180.0
    lbl1 = lbl2 = "Joint"

    print(f"\n  LIVE MODE  |  Exercise: {exercise}")
    print(f"  Controls:  Q=quit  SPACE=reset  M=exercise menu  1-9=exercise")
    print(f"  Threshold: {joint_type} angle < {start_ang}° triggers recording\n")

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        fc += 1
        if fc % 20 == 0:
            fps = 20.0 / max(time.time()-fps_t, 1e-3); fps_t = time.time()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = pose.process(rgb)
        rgb.flags.writeable = True

        skel_col = C_GREY

        if res.pose_landmarks:
            lm     = res.pose_landmarks
            coords = lm_to_coords(lm)
            feats  = frame_features(coords, prev_coords)
            prev_coords = coords.copy()

            ang1, ang2, lbl1, lbl2 = get_primary_angles(coords, joint_type)
            both_bent     = ang1 < start_ang and ang2 < start_ang
            both_straight = ang1 > end_ang   and ang2 > end_ang

            if state == WAITING:
                if both_bent:
                    state=RECORDING; rec_buffer=[feats]; squat_deep=True
                    print(f"  ▶ RECORDING ({lbl1}={ang1:.0f}° {lbl2}={ang2:.0f}°)")

            elif state == RECORDING:
                rec_buffer.append(feats)
                skel_col = C_YELLOW
                if both_bent: squat_deep = True
                stood_up = squat_deep and both_straight and len(rec_buffer)>=MIN_REP_FRAMES
                too_long = len(rec_buffer) >= MAX_REP_FRAMES
                if stood_up or too_long:
                    print(f"  ■ CLASSIFYING ({len(rec_buffer)} frames)")
                    state       = CLASSIFYING
                    last_result = classify(model, scaler, rec_buffer)
                    lbl = {0:"CORRECT", 1:"COMPENSATORY", -1:"UNCERTAIN"}[last_result["label"]]
                    print(f"  → {lbl}  C:{last_result['prob_correct']*100:.1f}%  "
                          f"I:{last_result['prob_incorrect']*100:.1f}%")

            elif state == CLASSIFYING:
                skel_col = (C_GREEN if last_result["label"]==0 else
                            C_RED   if last_result["label"]==1 else C_ORANGE)
                if time.time() >= last_result["hold_until"]:
                    state=WAITING; rec_buffer=[]; squat_deep=False; prev_coords=None
                    print("  ◉ Ready for next rep\n")

            draw_skeleton(frame, lm, skel_col, w, h)
            draw_joint_angles(frame, lm, w, h, joint_type)

        else:
            if state == RECORDING:
                state=WAITING; rec_buffer=[]; squat_deep=False
                print("  [WARN] Person lost — recording aborted")

        draw_hud(frame, state, len(rec_buffer) if state==RECORDING else 0,
                 last_result if state==CLASSIFYING else None,
                 exercise, fps, ang1, ang2, lbl1, lbl2, start_ang,
                 show_menu, "live")

        cv2.imshow("Movement Classifier", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord(" "):
            state=WAITING; rec_buffer=[]; last_result=None
            prev_coords=None; squat_deep=False; print("  [RESET]")
        elif key == ord("m"):
            show_menu = not show_menu
        elif ord("1") <= key <= ord("9"):
            idx = key - ord("1")
            if idx < len(EXERCISES):
                exercise   = EXERCISES[idx]
                model, scaler = mgr.get(exercise)
                thresh     = EXERCISE_THRESHOLDS.get(exercise, DEFAULT_THRESH)
                start_ang, end_ang, joint_type = thresh
                state=WAITING; rec_buffer=[]; last_result=None
                prev_coords=None; squat_deep=False
                print(f"  → Exercise: {exercise}  (threshold: {joint_type}<{start_ang}°)")

    cap.release(); cv2.destroyAllWindows(); pose.close()


# ── VIDEO MODE ────────────────────────────────────────────────────────────────

def run_video(args, mgr):
    if not os.path.isfile(args.input):
        sys.exit(f"Video file not found: {args.input}")

    cap = cv2.VideoCapture(args.input)
    fps_in  = cap.get(cv2.CAP_PROP_FPS) or 30
    w       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    exercise = args.exercise
    model, scaler = mgr.get(exercise)
    thresh   = EXERCISE_THRESHOLDS.get(exercise, DEFAULT_THRESH)
    start_ang, end_ang, joint_type = thresh

    mp_pose = mp.solutions.pose
    pose    = mp_pose.Pose(model_complexity=1, smooth_landmarks=True,
                           min_detection_confidence=0.55,
                           min_tracking_confidence=0.50)

    # Output video writer
    out_path = os.path.splitext(args.input)[0] + "_analysed.mp4"
    fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
    writer   = cv2.VideoWriter(out_path, fourcc, fps_in, (w,h))

    state=WAITING; rec_buffer=[]; prev_coords=None
    last_result=None; squat_deep=False; reps=[]
    ang1=ang2=180.0; lbl1=lbl2="Joint"

    print(f"\n  VIDEO MODE  |  {args.input}")
    print(f"  Exercise: {exercise}  |  Total frames: {total}")

    frame_num = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_num += 1
        if frame_num % 50 == 0:
            print(f"  Processing frame {frame_num}/{total} ...", end="\r")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = pose.process(rgb)
        rgb.flags.writeable = True

        skel_col = C_GREY

        if res.pose_landmarks:
            lm     = res.pose_landmarks
            coords = lm_to_coords(lm)
            feats  = frame_features(coords, prev_coords)
            prev_coords = coords.copy()

            ang1, ang2, lbl1, lbl2 = get_primary_angles(coords, joint_type)
            both_bent     = ang1 < start_ang and ang2 < start_ang
            both_straight = ang1 > end_ang   and ang2 > end_ang

            if state == WAITING:
                if both_bent:
                    state=RECORDING; rec_buffer=[feats]; squat_deep=True

            elif state == RECORDING:
                rec_buffer.append(feats)
                skel_col = C_YELLOW
                if both_bent: squat_deep = True
                stood_up = squat_deep and both_straight and len(rec_buffer)>=MIN_REP_FRAMES
                too_long = len(rec_buffer) >= MAX_REP_FRAMES
                if stood_up or too_long:
                    state       = CLASSIFYING
                    last_result = classify(model, scaler, rec_buffer)
                    last_result["hold_until"] = time.time() + 99999  # hold until next rep
                    reps.append(last_result.copy())

            elif state == CLASSIFYING:
                skel_col = (C_GREEN if last_result["label"]==0 else
                            C_RED   if last_result["label"]==1 else C_ORANGE)
                # After result shown long enough, reset for next rep
                if both_bent and len(rec_buffer) == 0:
                    state=WAITING; rec_buffer=[]; squat_deep=False; prev_coords=None

            draw_skeleton(frame, lm, skel_col, w, h)
            draw_joint_angles(frame, lm, w, h, joint_type)

        draw_hud(frame, state, len(rec_buffer) if state==RECORDING else 0,
                 last_result if state==CLASSIFYING else None,
                 exercise, fps_in, ang1, ang2, lbl1, lbl2, start_ang,
                 False, "video")

        # Frame counter
        cv2.putText(frame, f"Frame {frame_num}/{total}", (14, h-14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_GREY, 1, cv2.LINE_AA)

        writer.write(frame)
        cv2.imshow("Video Analysis — Q to quit early", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"): break

    cap.release(); writer.release(); cv2.destroyAllWindows(); pose.close()

    print(f"\n\n  -- Video Analysis Complete --")
    print(f"  Output saved: {out_path}")
    print(f"  Reps detected: {len(reps)}")
    for i, r in enumerate(reps):
        lbl = {0:"CORRECT", 1:"COMPENSATORY", -1:"UNCERTAIN"}[r["label"]]
        print(f"    Rep {i+1}: {lbl}  "
              f"(C:{r['prob_correct']*100:.1f}%  I:{r['prob_incorrect']*100:.1f}%)")


# ── IMAGE MODE ────────────────────────────────────────────────────────────────

def run_image(args, mgr):
    if not os.path.isfile(args.input):
        sys.exit(f"Image file not found: {args.input}")

    frame    = cv2.imread(args.input)
    if frame is None: sys.exit(f"Could not read image: {args.input}")
    h, w     = frame.shape[:2]

    exercise = args.exercise
    model, scaler = mgr.get(exercise)
    thresh   = EXERCISE_THRESHOLDS.get(exercise, DEFAULT_THRESH)
    start_ang, end_ang, joint_type = thresh

    mp_pose = mp.solutions.pose
    pose    = mp_pose.Pose(model_complexity=2, static_image_mode=True,
                           min_detection_confidence=0.5)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)
    pose.close()

    if not res.pose_landmarks:
        print("  [ERROR] No person detected in the image.")
        cv2.putText(frame, "No person detected", (20, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, C_RED, 3)
        cv2.imshow("Image Analysis", frame); cv2.waitKey(0); cv2.destroyAllWindows()
        return

    lm     = res.pose_landmarks
    coords = lm_to_coords(lm)

    # For a single image, replicate the frame to create a synthetic sequence
    feats  = frame_features(coords, None)
    frames = [feats] * SEQ_LENGTH   # static posture — same frame repeated
    result = classify(model, scaler, frames)

    ang1, ang2, lbl1, lbl2 = get_primary_angles(coords, joint_type)

    draw_skeleton(frame, lm, C_GREY, w, h)
    draw_joint_angles(frame, lm, w, h, joint_type)
    draw_hud(frame, CLASSIFYING, 0, result,
             exercise, 0, ang1, ang2, lbl1, lbl2, start_ang,
             False, "image")

    label  = result["label"]
    colour = C_GREEN if label==0 else C_RED if label==1 else C_ORANGE
    lbl_txt= {0:"CORRECT FORM", 1:"COMPENSATORY", -1:"UNCERTAIN"}[label]
    cv2.putText(frame, f"[IMAGE] {lbl_txt}  {result['confidence']*100:.1f}%",
                (14, h-14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)

    # Save annotated image
    out_path = os.path.splitext(args.input)[0] + "_analysed.jpg"
    cv2.imwrite(out_path, frame)
    print(f"\n  Image analysis: {lbl_txt}  ({result['confidence']*100:.1f}% confidence)")
    print(f"  {lbl1}: {ang1:.1f}°   {lbl2}: {ang2:.1f}°")
    print(f"  Annotated image saved → {out_path}")

    cv2.imshow("Image Analysis — press any key to close", frame)
    cv2.waitKey(0); cv2.destroyAllWindows()


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Movement classifier — live / video / image",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--mode",     choices=["live","video","image"], default="live",
                   help="Input mode:\n  live  = webcam\n  video = video file\n  image = single image")
    p.add_argument("--exercise", default="Deep Squat",
                   help="Exercise name (must match folder name exactly)")
    p.add_argument("--model",    default="outputs/best_model.keras",
                   help="Path to global model file")
    p.add_argument("--scaler",   default="scaler.pkl",
                   help="Path to global scaler.pkl")
    p.add_argument("--per_exercise", action="store_true",
                   help="Use per-exercise models from --model_dir")
    p.add_argument("--model_dir",default="outputs",
                   help="Folder containing per-exercise model_*.keras files")
    p.add_argument("--input",    default=None,
                   help="Path to video/image file (required for --mode video/image)")
    p.add_argument("--camera",   type=int, default=0,
                   help="Camera index for live mode (default: 0)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.exercise not in EXERCISES:
        print(f"  [WARN] '{args.exercise}' not in known list. Known exercises:")
        for i,e in enumerate(EXERCISES): print(f"    {i+1}. {e}")

    mgr = ModelManager(args)

    if args.mode == "live":
        run_live(args, mgr)
    elif args.mode == "video":
        if not args.input: sys.exit("--input required for video mode")
        run_video(args, mgr)
    elif args.mode == "image":
        if not args.input: sys.exit("--input required for image mode")
        run_image(args, mgr)
