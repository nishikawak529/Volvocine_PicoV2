# サーバー側で管理するパラメータ
# エージェントIDごとのomega値を配列で管理
import math
import os
import re

omega_values = {
    0: 3.14 * 2.4,    # エージェント12の周波数
}
#default_omega = 3.14 * 2.5 # デフォルト周波数（未定義IDの場合）
default_omega = 3.14 * 3.0 # デフォルト周波数（未定義IDの場合）

# 光センサ・フィードバック制御パラメータ (全エージェント共通)
light_tau_sec = 0.0             # 光センサ一次遅れフィルタの時定数 [s] (0.0でフィルタなし)
light_feedback_gain = 0.0       # 光センサによる振幅減衰ゲイン (0.0〜1.0)
light_feedback_omega_gain = -0.0 # 光センサによる自然周波数ゲイン (正: 周波数低下, 負: 周波数増加)
min_amplitude_ratio = 0.6       # 最小振幅倍率 (0.0〜1.0)

# 初期位相設定 (エージェントIDごとに指定可能: "random" または 0.0〜6.28 などのラジアン数値)
initial_phase_values = {
    # 12: 0.0,      # エージェント12の初期位相 [rad]
    # 1: "random",  # エージェント1はランダム
}
default_initial_phase = "random"  # 未定義エージェント用のデフォルト初期位相

feedback_tau_sec = 0.0  # (その他/元々の) 一次遅れフィルタの時定数 [s]
kappa = 7       # フィードバックゲイン
alpha = -3.14*1.0
servo_center = 70.0  # サーボ中心角度
servo_amplitude = 50.0 # サーボ振幅
stop_agent_id = 4      # 停止対象のエージェントID (0の場合はどのも停止しない等を意味づけることも可能)
stop_delay_seconds = 30000 # 停止までの秒数

# PRCのフーリエ係数（0..prc_harmonics を使用）
# z(psi) = Σ [ prc_a[n] * cos(n*psi) + prc_b[n] * sin(n*psi) ]
#
# PRC_MODE:
#   "file"      : gamma_exports の snippet から読み込む
#   "sin_alpha" : sin(theta + alpha) のフーリエ係数を alpha から生成する
# ここを書き換えてモードを切り替える。
PRC_MODE = "sin_alpha"
#PRC_MODE = "file"
PRC_SIN_ALPHA_HARMONICS = 10
PRC_SOURCE_DIR = os.environ.get(
    "PRC_SOURCE_DIR",
    os.path.join("gamma_exports")
)
PRC_SOURCE_FILE = "prc_snippet_target_optimal_z_psid_0.76pi.txt"


def load_prc_from_directory(source_dir, source_file=PRC_SOURCE_FILE):
    """PRC snippet txt からフーリエ係数を読み込む。"""
    source_path = os.path.join(source_dir, source_file)
    if not os.path.isfile(source_path):
        raise FileNotFoundError(f"PRC snippet file not found: {source_path}")

    with open(source_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    harmonics = None
    harmonics_pattern = re.compile(r"^\s*prc_harmonics\s*=\s*(\d+)\s*$")
    for line in lines:
        m = harmonics_pattern.match(line)
        if m:
            harmonics = int(m.group(1))
            break

    if harmonics is None:
        raise ValueError(f"prc_harmonics not found in {source_path}")

    a = [0.0] * (harmonics + 1)
    b = [0.0] * (harmonics + 1)
    num_pattern = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    a_pattern = re.compile(rf"^\s*prc_a\[(\d+)\]\s*=\s*({num_pattern})\s*$")
    b_pattern = re.compile(rf"^\s*prc_b\[(\d+)\]\s*=\s*({num_pattern})\s*$")

    for line in lines:
        m_a = a_pattern.match(line)
        if m_a:
            idx = int(m_a.group(1))
            if 0 <= idx <= harmonics:
                a[idx] = float(m_a.group(2))
            continue

        m_b = b_pattern.match(line)
        if m_b:
            idx = int(m_b.group(1))
            if 0 <= idx <= harmonics:
                b[idx] = float(m_b.group(2))

    return harmonics, a, b


def build_sin_alpha_prc(alpha_rad, harmonics):
    """sin(theta + alpha) のフーリエ係数を生成する。"""
    if harmonics < 1:
        raise ValueError("PRC_SIN_ALPHA_HARMONICS must be >= 1")

    a = [0.0] * (harmonics + 1)
    b = [0.0] * (harmonics + 1)

    # sin(theta + alpha) = sin(alpha) * cos(theta) + cos(alpha) * sin(theta)
    a[1] = math.sin(alpha_rad)
    b[1] = math.cos(alpha_rad)
    return harmonics, a, b


def load_prc_coefficients():
    """設定されたPRC_MODEに応じてフーリエ係数を用意する。"""
    if PRC_MODE in ("file", "gamma", "gamma_export", "gammaexport"):
        harmonics, a, b = load_prc_from_directory(PRC_SOURCE_DIR)
        source = os.path.join(PRC_SOURCE_DIR, PRC_SOURCE_FILE)
        print(f"[INFO] Loaded PRC from {source}")
        return harmonics, a, b

    if PRC_MODE in ("sin_alpha", "sin", "formula"):
        harmonics, a, b = build_sin_alpha_prc(alpha, PRC_SIN_ALPHA_HARMONICS)
        print(
            f"[INFO] Generated PRC from sin(theta + alpha): "
            f"alpha={alpha:.6f}, harmonics={harmonics}"
        )
        return harmonics, a, b

    raise ValueError(
        f"Unsupported PRC_MODE: {PRC_MODE!r}. "
        "Use 'file' or 'sin_alpha'."
    )


try:
    prc_harmonics, prc_a, prc_b = load_prc_coefficients()
except Exception as e:
    raise RuntimeError(f"Failed to prepare PRC coefficients. {e}") from e




def build_prc_payload():
    """PRC係数をレスポンス文字列へ展開"""
    fields = [f"prc_n:{prc_harmonics}"]
    for n in range(0, prc_harmonics + 1):
        fields.append(f"prc_a{n}:{prc_a[n]:.6f}")
        fields.append(f"prc_b{n}:{prc_b[n]:.6f}")
    return ",".join(fields)


def format_payload_for_log(payload, max_prc_order=3):
    """payload文字列を横長で見やすい形式に整形（PRCはmax_prc_order次まで表示）"""
    fields = []
    for item in payload.split(','):
        if ':' in item:
            key, value = item.split(':', 1)
            fields.append((key, value))

    base_items = []
    prc_n = None
    prc_items = {}

    for key, value in fields:
        if key == "prc_n":
            prc_n = value
        elif key.startswith("prc_a") or key.startswith("prc_b"):
            suffix = key[5:]
            if suffix.isdigit():
                idx = int(suffix)
                if idx <= max_prc_order:
                    prc_items[key] = value
        else:
            base_items.append(f"{key}={value}")

    prc_parts = []
    if prc_n is not None:
        prc_parts.append(f"prc_n={prc_n}")
    for n in range(0, max_prc_order + 1):
        a_key = f"prc_a{n}"
        b_key = f"prc_b{n}"
        if a_key in prc_items:
            prc_parts.append(f"a{n}={prc_items[a_key]}")
        if b_key in prc_items:
            prc_parts.append(f"b{n}={prc_items[b_key]}")

    base_str = ", ".join(base_items)
    prc_str = ", ".join(prc_parts)
    if prc_str:
        prc_str += ", ..."
    return f"{base_str} | {prc_str}" if prc_str else base_str

def get_omega_for_agent(agent_id):
    """
    エージェントIDに応じたomega値を取得する関数
    """
    return omega_values.get(agent_id, default_omega)

def get_initial_phase_for_agent(agent_id):
    """
    エージェントIDに応じた初期位相設定 ("random" または 数値 [rad]) を取得する関数
    """
    return initial_phase_values.get(agent_id, default_initial_phase)

def handle_handshake(sock, data, addr):
    """
    クライアントからのハンドシェイクメッセージに応答する関数。
    """
    handshake_message = "HELLO"
    try:
        if data.decode('utf-8') == handshake_message:
            response = "READY"
            sock.sendto(response.encode('utf-8'), addr)
            print(f"[INFO] Handshake response sent to {addr}")
    except UnicodeDecodeError:
        print(f"[WARN] Received non-UTF-8 data from {addr}, ignoring.")

def handle_parameter_request(sock, data, addr):
    """
    パラメータリクエストを処理し、デバッグ情報を表示
    """
    request_str = data.decode('utf-8')

    # リクエストデータを解析
    if request_str.startswith("REQUEST_PARAMS"):
        try:
            # デバッグ情報を解析
            agent_id = None
            voltage = 0.0
            for part in request_str.split(',')[1:]:
                key, value = part.split(':', 1)
                if key == "id":
                    agent_id = int(value)
                elif key == "bus_v":
                    voltage = float(value)
                elif key == "analog26":
                    voltage = (int(value) / 4095) * 3.3 * 2

            if agent_id is None:
                raise ValueError("missing id")

            # エージェントIDに応じたomega値および初期位相を取得
            omega = get_omega_for_agent(agent_id)
            init_phase_val = get_initial_phase_for_agent(agent_id)
            init_phase_str = str(init_phase_val).strip()

            # サーバー側のパラメータを送信
            response = (
                f"omega:{omega:.2f},kappa:{kappa:.2f},"
                f"center:{servo_center:.1f},amplitude:{servo_amplitude:.1f},"
                f"stop_id:{stop_agent_id},stop_delay:{stop_delay_seconds},"
                f"feedback_tau:{feedback_tau_sec:.3f},"
                f"light_tau:{light_tau_sec:.3f},"
                f"light_gain:{light_feedback_gain:.2f},"
                f"light_omega_gain:{light_feedback_omega_gain:.2f},"
                f"min_amp_ratio:{min_amplitude_ratio:.2f},"
                f"init_phase:{init_phase_str},"
                f"{build_prc_payload()}"
            )

            sock.sendto(response.encode('utf-8'), addr)
            print(
                f"[INFO] Sent parameters | id={agent_id}, O={omega:.2f}, V={voltage:.2f} | "
                f"{format_payload_for_log(response, max_prc_order=2)}"
            )
            return agent_id

        except (IndexError, ValueError) as e:
            print(f"[ERROR] Failed to parse parameter request: {request_str}")
            print(f"[ERROR] {e}")
    else:
        print(f"[WARN] Invalid parameter request from {addr}: {request_str}")
