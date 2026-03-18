import math
from io import BytesIO

import cv2
import numpy as np
import streamlit as st
from PIL import Image


# =========================================================
# Page config
# =========================================================
st.set_page_config(page_title="Dartilou", layout="wide")


# =========================================================
# Dartboard model
# =========================================================
SECTOR_ORDER = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]

R_BULL_INNER = 0.035
R_BULL_OUTER = 0.085
R_TRIPLE_INNER = 0.53
R_TRIPLE_OUTER = 0.60
R_DOUBLE_INNER = 0.90
R_DOUBLE_OUTER = 1.00


def angle_to_sector(angle_rad: float) -> int:
    deg = (math.degrees(angle_rad) + 360.0) % 360.0
    deg_top_cw = (90.0 - deg) % 360.0
    sector_index = int((deg_top_cw + 9.0) // 18.0) % 20
    return SECTOR_ORDER[sector_index]


def score_from_point(x, y, cx, cy, board_radius_px):
    dx = x - cx
    dy = y - cy
    r = math.hypot(dx, dy)
    rn = r / max(board_radius_px, 1.0)

    if rn <= R_BULL_INNER:
        return 50, False
    if rn <= R_BULL_OUTER:
        return 25, False
    if rn > R_DOUBLE_OUTER:
        return 0, False

    ang = math.atan2(dy, dx)
    sector_val = angle_to_sector(ang)

    if R_TRIPLE_INNER <= rn <= R_TRIPLE_OUTER:
        return 3 * sector_val, False
    if R_DOUBLE_INNER <= rn <= R_DOUBLE_OUTER:
        return 2 * sector_val, True

    return sector_val, False


# =========================================================
# Image helpers
# =========================================================
def uploaded_file_to_rgb(uploaded_file) -> np.ndarray:
    image = Image.open(uploaded_file).convert("RGB")
    return np.array(image)


def rgb_to_bytes(rgb: np.ndarray) -> bytes:
    image = Image.fromarray(rgb.astype(np.uint8))
    buf = BytesIO()
    image.save(buf, format="JPEG")
    return buf.getvalue()


# =========================================================
# Vision
# =========================================================
def detect_board_circle(rgb: np.ndarray):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 2)

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=200,
        param1=120,
        param2=35,
        minRadius=int(min(rgb.shape[:2]) * 0.18),
        maxRadius=int(min(rgb.shape[:2]) * 0.48),
    )

    if circles is None:
        return None

    circles = np.uint16(np.around(circles[0]))
    circles = sorted(circles, key=lambda c: c[2], reverse=True)
    x, y, r = circles[0]
    return int(x), int(y), int(r)


def diff_mask(baseline_rgb, current_rgb, cx, cy, r, ignore_points, ignore_radius_px=35):
    base = cv2.GaussianBlur(baseline_rgb, (5, 5), 0)
    cur = cv2.GaussianBlur(current_rgb, (5, 5), 0)
    diff = cv2.absdiff(cur, base)
    g = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)

    board_mask = np.zeros(g.shape, dtype=np.uint8)
    cv2.circle(board_mask, (cx, cy), int(r * 1.05), 255, -1)
    g = cv2.bitwise_and(g, g, mask=board_mask)

    _, th = cv2.threshold(g, 25, 255, cv2.THRESH_BINARY)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_DILATE, np.ones((3, 3), np.uint8), iterations=2)

    for (x, y) in ignore_points:
        cv2.circle(th, (int(x), int(y)), int(ignore_radius_px), 0, -1)

    return th


def detect_new_tip_from_mask(th, cx, cy, min_area=250):
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    chosen = None
    for c in contours:
        if cv2.contourArea(c) >= min_area:
            chosen = c
            break

    if chosen is None:
        return None

    pts = chosen.reshape(-1, 2)
    d2 = (pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2
    tip = pts[np.argmax(d2)]
    return int(tip[0]), int(tip[1])


def draw_board_overlay(rgb, cx, cy, r, tip=None, detected_score=None):
    img = rgb.copy()
    cv2.circle(img, (cx, cy), r, (0, 255, 0), 3)
    cv2.circle(img, (cx, cy), 5, (255, 0, 0), -1)

    if tip is not None:
        tx, ty = tip
        cv2.circle(img, (tx, ty), 10, (255, 0, 0), -1)
        if detected_score is not None:
            cv2.putText(
                img,
                f"Detected: {detected_score}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (255, 255, 255),
                3,
            )
    return img


# =========================================================
# Game logic
# =========================================================
def checkout_suggestion(score: int) -> str:
    if score > 170:
        return "Build: aim T20"
    specials = {
        170: "T20 T20 Bull",
        167: "T20 T19 Bull",
        164: "T20 T18 Bull",
        161: "T20 T17 Bull",
        160: "T20 T20 D20",
        158: "T20 T20 D19",
        157: "T20 T19 D20",
        156: "T20 T20 D18",
    }
    if score in specials:
        return specials[score]
    if score == 50:
        return "Bull"
    if score <= 40 and score % 2 == 0:
        return f"D{score // 2}"
    if 41 <= score <= 60:
        return "Setup to leave a double"
    return "T20 then setup double"


class DartGame:
    def __init__(self, start_score, players, require_double_out=True):
        self.start_score = start_score
        self.players = players
        self.require_double_out = require_double_out
        self.scores = {p: start_score for p in players}
        self.current = 0
        self.turn_start = start_score

    @property
    def player(self):
        return self.players[self.current]

    def start_turn(self):
        self.turn_start = self.scores[self.player]

    def apply_turn(self, points, last_was_double):
        p = self.player
        new_score = self.scores[p] - points

        if new_score < 0 or (self.require_double_out and new_score == 1):
            self.scores[p] = self.turn_start
            msg = "BUST ❌ (reset)"
        elif new_score == 0 and self.require_double_out and not last_was_double:
            self.scores[p] = self.turn_start
            msg = "BUST ❌ (finish on double required)"
        else:
            self.scores[p] = new_score
            msg = f"{p}: {new_score}"
            if new_score == 0:
                msg = f"🎉 {p} WINS!"

        self.current = (self.current + 1) % len(self.players)
        self.start_turn()
        return msg

    def scoreboard_lines(self):
        lines = []
        current_player = self.players[self.current]
        for p in self.players:
            marker = "👉" if p == current_player else "  "
            lines.append(f"{marker} {p}: {self.scores[p]}")
        return lines


# =========================================================
# Session state init
# =========================================================
def init_state():
    defaults = {
        "game_created": False,
        "game": None,
        "baseline_rgb": None,
        "board_circle": None,
        "seen_tips": [],
        "turn_points": 0,
        "turn_last_double": False,
        "dart_index": 1,
        "pending_detected_score": None,
        "pending_detected_double": False,
        "pending_tip": None,
        "pending_overlay": None,
        "status_message": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()


# =========================================================
# Sidebar setup
# =========================================================
st.sidebar.title("Dartilou Setup")

game_mode = st.sidebar.selectbox("Game", ["301", "501", "Custom"])
custom_score = st.sidebar.number_input("Custom start", min_value=2, value=701, step=1)
num_players = st.sidebar.selectbox("Players", [1, 2], index=0)

player1 = st.sidebar.text_input("Player 1", value="Nito")
player2 = st.sidebar.text_input("Player 2", value="Player 2")

double_out = st.sidebar.checkbox("Double out", value=True)

if st.sidebar.button("Start new game"):
    start_score = 301 if game_mode == "301" else 501 if game_mode == "501" else int(custom_score)
    players = [player1.strip() or "Nito"]
    if num_players == 2:
        players.append(player2.strip() or "Player 2")

    st.session_state.game = DartGame(start_score, players, require_double_out=double_out)
    st.session_state.game.start_turn()
    st.session_state.game_created = True
    st.session_state.baseline_rgb = None
    st.session_state.board_circle = None
    st.session_state.seen_tips = []
    st.session_state.turn_points = 0
    st.session_state.turn_last_double = False
    st.session_state.dart_index = 1
    st.session_state.pending_detected_score = None
    st.session_state.pending_detected_double = False
    st.session_state.pending_tip = None
    st.session_state.pending_overlay = None
    st.session_state.status_message = "New game started."


# =========================================================
# Layout
# =========================================================
st.title("🎯 Dartilou")
left, right = st.columns([1.3, 1])

with right:
    st.subheader("Scoreboard")
    if st.session_state.game_created and st.session_state.game is not None:
        for line in st.session_state.game.scoreboard_lines():
            st.text(line)

        current_player = st.session_state.game.player
        remaining = st.session_state.game.scores[current_player]
        st.metric("Current player", current_player)
        st.metric("Remaining", remaining)
        st.metric("Turn total", st.session_state.turn_points)
        st.write("Suggestion:", checkout_suggestion(remaining))
        st.write("Current dart:", st.session_state.dart_index)
    else:
        st.info("Start a new game from the sidebar.")

    st.subheader("Turn actions")
    col_a, col_b = st.columns(2)

    with col_a:
        if st.button("Approve detected dart", use_container_width=True):
            if st.session_state.pending_detected_score is None:
                st.session_state.status_message = "No detected dart to approve."
            else:
                st.session_state.turn_points += st.session_state.pending_detected_score
                st.session_state.turn_last_double = st.session_state.pending_detected_double
                if st.session_state.pending_tip is not None:
                    st.session_state.seen_tips.append(st.session_state.pending_tip)
                st.session_state.status_message = (
                    f"Accepted dart {st.session_state.dart_index}: "
                    f"{st.session_state.pending_detected_score}"
                )
                st.session_state.dart_index += 1
                st.session_state.pending_detected_score = None
                st.session_state.pending_detected_double = False
                st.session_state.pending_tip = None

    with col_b:
        if st.button("Reject detected dart", use_container_width=True):
            st.session_state.pending_detected_score = None
            st.session_state.pending_detected_double = False
            st.session_state.pending_tip = None
            st.session_state.pending_overlay = None
            st.session_state.status_message = "Detection rejected. Capture again."

    col_c, col_d = st.columns(2)

    with col_c:
        if st.button("End turn", use_container_width=True):
            if st.session_state.game_created and st.session_state.game is not None:
                msg = st.session_state.game.apply_turn(
                    st.session_state.turn_points,
                    st.session_state.turn_last_double,
                )
                st.session_state.turn_points = 0
                st.session_state.turn_last_double = False
                st.session_state.dart_index = 1
                st.session_state.pending_detected_score = None
                st.session_state.pending_detected_double = False
                st.session_state.pending_tip = None
                st.session_state.pending_overlay = None
                st.session_state.status_message = f"Turn ended. {msg}"

    with col_d:
        if st.button("Reset seen darts", use_container_width=True):
            st.session_state.seen_tips = []
            st.session_state.pending_detected_score = None
            st.session_state.pending_detected_double = False
            st.session_state.pending_tip = None
            st.session_state.pending_overlay = None
            st.session_state.status_message = "Seen darts cleared."

    if st.session_state.status_message:
        st.success(st.session_state.status_message)


with left:
    st.subheader("Camera")

    if not st.session_state.game_created:
        st.warning("Start a new game first.")
    else:
        baseline_photo = st.camera_input("Capture baseline once", key="baseline_capture")
        if baseline_photo is not None and st.button("Use this as baseline"):
            baseline_rgb = uploaded_file_to_rgb(baseline_photo)
            circle = detect_board_circle(baseline_rgb)

            if circle is None:
                st.session_state.status_message = (
                    "Could not detect dartboard circle. Move closer and center the board."
                )
            else:
                st.session_state.baseline_rgb = baseline_rgb
                st.session_state.board_circle = circle
                st.session_state.seen_tips = []
                cx, cy, r = circle
                st.session_state.pending_overlay = draw_board_overlay(baseline_rgb, cx, cy, r)
                st.session_state.status_message = "Baseline saved."

        if st.session_state.baseline_rgb is not None and st.session_state.board_circle is not None:
            current_photo = st.camera_input("Capture current board", key="current_capture")

            if current_photo is not None and st.button("Detect dart from current photo"):
                current_rgb = uploaded_file_to_rgb(current_photo)
                cx, cy, r = st.session_state.board_circle

                th = diff_mask(
                    st.session_state.baseline_rgb,
                    current_rgb,
                    cx,
                    cy,
                    r,
                    ignore_points=st.session_state.seen_tips,
                    ignore_radius_px=int(r * 0.06),
                )
                tip = detect_new_tip_from_mask(th, cx, cy)

                if tip is None:
                    st.session_state.pending_detected_score = None
                    st.session_state.pending_detected_double = False
                    st.session_state.pending_tip = None
                    st.session_state.pending_overlay = cv2.cvtColor(th, cv2.COLOR_GRAY2RGB)
                    st.session_state.status_message = (
                        "Could not detect a new dart. Keep the phone fixed and retry."
                    )
                else:
                    tx, ty = tip
                    pts, is_double = score_from_point(tx, ty, cx, cy, r)
                    overlay = draw_board_overlay(current_rgb, cx, cy, r, tip=tip, detected_score=pts)

                    st.session_state.pending_detected_score = pts
                    st.session_state.pending_detected_double = is_double
                    st.session_state.pending_tip = tip
                    st.session_state.pending_overlay = overlay
                    st.session_state.status_message = f"Detected dart score: {pts}"

        if st.session_state.pending_overlay is not None:
            st.image(
                rgb_to_bytes(st.session_state.pending_overlay),
                caption="Latest analysis",
                use_container_width=True,
            )